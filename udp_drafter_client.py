import socket
import pickle
import torch
import time
from transformers import AutoTokenizer, AutoModelForCausalLM
from utils.logits_processor import GreedyProcessor

class DrafterClient:
    def __init__(self, server_address, server_port=5001, device="cuda:0"):
        """
        Drafter Client - Runs on l40
        Generates draft tokens using Llama 3.2 1B drafter model
        """
        self.server_address = (server_address, server_port)
        self.device = device
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)
        self.sock.settimeout(10.0)
        
        # Load drafter model (smaller, faster model) - Official Meta Llama 3.2 1B
        print(f"Loading drafter model on {device}...")
        self.tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B-Instruct")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.drafter = AutoModelForCausalLM.from_pretrained(
            "meta-llama/Llama-3.2-1B-Instruct",  # Official Meta Llama 3.2 1B
            device_map=device,
            torch_dtype=torch.float16 if device != "cpu" else torch.float32,
            use_safetensors=True  # Use safe tensor format to avoid security issues
        )
        self.drafter.eval()
        self.logits_processor = GreedyProcessor()
        
        print("Drafter client initialized successfully!")
    
    def generate_drafts(self, input_ids, gamma=4, current_position=0, drafter_cache=None):
        """Generate gamma draft tokens using proper speculative decoding"""
        drafts = []
        draft_probs = []  # Store only the probabilities for drafted tokens
        
        # CRITICAL FIX: Create a working copy of input_ids for draft generation
        # Don't modify the original input_ids until verification is complete
        draft_input_ids = input_ids.clone()
        
        with torch.no_grad():
            for k in range(gamma):
                Mq = self.drafter(
                    input_ids=draft_input_ids[..., :current_position + k],
                    past_key_values=drafter_cache,
                    use_cache=True,
                )
                drafter_cache = Mq.past_key_values
        
                draft_logits = Mq.logits[..., -1, :]
                probs = self.logits_processor(draft_logits)
                xi = self.logits_processor.sample(probs)
                
                # Store only the probability for the specific drafted token
                draft_token_prob = probs[0, xi.item()].item()
                
                drafts.append(xi.item())
                draft_probs.append(draft_token_prob)
                # Add draft to the working copy only (not the original input_ids)
                draft_input_ids[0, current_position + k] = xi
        
        return drafts, draft_probs, drafter_cache
    
    def send_draft_request(self, input_ids, gamma, current_position, drafts=None, q_probs=None):
        """Send draft generation request to target server"""
        try:
            if drafts is None:
                drafts, q_probs = self.generate_drafts(input_ids, gamma, current_position)
            
            # CRITICAL FIX: Create input_ids WITH drafts for target verification
            # This matches the original speculative_decoding.py behavior
            verification_input = input_ids.clone()
            for k, draft in enumerate(drafts):
                verification_input[0, current_position + k] = draft
                #print(f"drafting....................!!!!!!!{draft}")
            # Send input_ids including drafts (matches original algorithm)
            request_data = {
                'type': 'draft_verification',
                'input_ids': verification_input[..., :current_position + gamma].cpu().tolist(),
                'drafts': drafts,
                'current_position': current_position,
                'gamma': gamma,
                'q_probs': q_probs
            }
            # DEBUG: Show request being sent to server
            print(f"DEBUG: Sending to server - position: {current_position}, drafts: {drafts}, gamma: {gamma}")
            print(f"DEBUG: q_probs: {q_probs}")
            serialized_data = pickle.dumps(request_data)
            self.sock.sendto(serialized_data, self.server_address)
            
            response_data, server = self.sock.recvfrom(8192)
            response = pickle.loads(response_data)
            
            return response
            
        except socket.timeout:
            print("Timeout waiting for server response")
            return None
        except Exception as e:
            print(f"Error in draft request: {e}")
            return None
    
    def speculative_generate(self, prompt, max_gen_len=50, gamma=4):
        """Main speculative generation loop"""
        inputs = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        prompt_len = inputs.shape[1]
        
        total_len = min(2048, prompt_len + max_gen_len)
        pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        input_ids = torch.full((1, total_len), pad_token_id, 
                              dtype=torch.long, device=self.device)
        input_ids[0, :prompt_len] = inputs[0]
        
        current_position = prompt_len
        generated_tokens = []
        drafts_accepted = 0
        total_drafts = 0
        drafter_cache = None
        
        while current_position < total_len - gamma:
            corrected_gamma = min(gamma, total_len - current_position - 1)
            
            # DEBUG: Show current input context
            current_text = self.tokenizer.decode(input_ids[0, :current_position], skip_special_tokens=True)
            print(f"DEBUG: Current position {current_position}, context: '{current_text}'")
            
            drafts, q_probs, drafter_cache = self.generate_drafts(input_ids, corrected_gamma, current_position, drafter_cache)
            print(f"DEBUG: Generated drafts: {drafts}")
            
            # DEBUG: Show what drafts would look like as text
            draft_text = self.tokenizer.decode(drafts, skip_special_tokens=True)
            print(f"DEBUG: Draft tokens as text: '{draft_text}'")
            
            response = self.send_draft_request(input_ids, corrected_gamma, current_position, drafts, q_probs)
            print(f"DEBUG: Got response: {response}")
            
            if response is None:
                print("Failed to get response from server, stopping generation")
                break
            
            # Check for error response from server
            if response.get('type') == 'error':
                print(f"Server error: {response.get('message', 'Unknown error')}")
                break
            
            accepted_count = response.get('accepted_count', 0)
            accepted_tokens = drafts[:accepted_count]
            next_token = response['next_token']
            
            drafts_accepted += accepted_count  # Tracks how many drafts were accepted total
            total_drafts += corrected_gamma    # Tracks how many drafts were generated total
            
            # CRITICAL FIX: Clear ALL draft positions first, then set accepted + next token
            # This matches the original speculative_decoding.py logic (line 176-177)
            input_ids[0, current_position:current_position + corrected_gamma] = pad_token_id
            
            # Set accepted tokens
            for i in range(accepted_count):
                input_ids[0, current_position + i] = accepted_tokens[i]
                generated_tokens.append(accepted_tokens[i])
            
            # Set the next token (from target model)
            input_ids[0, current_position + accepted_count] = next_token
            generated_tokens.append(next_token)
            
            # DEBUG: Show cache state  
            if drafter_cache is not None and len(drafter_cache.key_cache) > 0:
                key_shape = drafter_cache.key_cache[0].shape if drafter_cache.key_cache[0] is not None else "None"
                print(f"DEBUG: Cache size: {key_shape}")
            
            # Cache pruning is not needed with newer Transformers versions
            # The cache continues to work perfectly without manual pruning
            # Skipping cache pruning to avoid compatibility issues
                
            current_position += accepted_count + 1
            
            if next_token == self.tokenizer.eos_token_id:
                break
        
        generated_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        acceptance_rate = drafts_accepted / total_drafts if total_drafts > 0 else 0
        
        return generated_text, acceptance_rate
    
    def close(self):
        self.sock.close()

if __name__ == "__main__":
    SERVER_IP = "10.100.192.218"
    
    # Initialize drafter client with Llama 3.2 1B
    client = DrafterClient(SERVER_IP, server_port=5001, device="cuda:0")
    
    try:
        prompt = "The future of AI is"
        result, acceptance_rate = client.speculative_generate(
            prompt, 
            max_gen_len=30, 
            gamma=4
        )
        
        print(f"Generated text: {result}")
        print(f"Acceptance rate: {acceptance_rate:.2%}")
        
    except Exception as e:
        print(f"Error: {e}")
    finally:
        client.close()

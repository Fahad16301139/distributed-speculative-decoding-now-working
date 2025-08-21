import socket
import pickle
import torch
import time
from transformers import AutoTokenizer, AutoModelForCausalLM
from utils.logits_processor import GreedyProcessor, NucleusProcessor

class DrafterClient:
    def __init__(self, server_address, server_port=12345, device="cuda:0"):
        """
        Drafter Client - Runs on GTX 1060 (6GB)
        Generates draft tokens and sends them to target server for verification
        """
        self.server_address = (server_address, server_port)
        self.device = device
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(10.0)  # 10 second timeout
        
        # Load drafter model (smaller, faster model)
        print(f"Loading drafter model on {device}...")
        self.tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B-Instruct")
        self.drafter = AutoModelForCausalLM.from_pretrained(
            "meta-llama/Llama-3.2-1B-Instruct",
            device_map=device,
            torch_dtype=torch.float16
        )
        self.drafter.eval()
        
        # Logits processor
        self.logits_processor = GreedyProcessor()
        
        print("Drafter client initialized successfully!")
    
    def generate_drafts(self, input_ids, gamma=4, current_position=0):
        """Generate gamma draft tokens using the drafter model"""
        drafts = []
        draft_probs = []
        drafter_cache = None
        
        with torch.no_grad():
            for k in range(gamma):
                # Run drafter model
                outputs = self.drafter(
                    input_ids=input_ids[..., :current_position + k],
                    past_key_values=drafter_cache,
                    use_cache=True,
                )
                drafter_cache = outputs.past_key_values
                
                # Get draft token
                draft_logits = outputs.logits[..., -1, :]
                draft_probs_k = self.logits_processor(draft_logits)
                xi = self.logits_processor.sample(draft_probs_k)
                
                drafts.append(xi.item())
                draft_probs.append(draft_probs_k.cpu().numpy())
                
                # Update input_ids for next iteration
                input_ids[0, current_position + k] = xi
        
        return drafts, draft_probs
    
    def send_draft_request(self, input_ids, gamma, current_position):
        """Send draft generation request to target server"""
        try:
            # Generate drafts locally
            drafts, draft_probs = self.generate_drafts(input_ids, gamma, current_position)
            
            # Prepare data to send
            request_data = {
                'type': 'draft_verification',
                'input_ids': input_ids.cpu().tolist(),
                'drafts': drafts,
                'draft_probs': draft_probs,
                'current_position': current_position,
                'gamma': gamma,
                'timestamp': time.time()
            }
            
            # Serialize and send
            serialized_data = pickle.dumps(request_data)
            print(f"Sending {len(drafts)} drafts to target server...")
            self.sock.sendto(serialized_data, self.server_address)
            
            # Wait for response
            print("Waiting for verification response...")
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
        # Tokenize prompt
        inputs = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        prompt_len = inputs.shape[1]
        
        # Prepare input tensor
        total_len = min(2048, prompt_len + max_gen_len)
        input_ids = torch.full((1, total_len), self.tokenizer.pad_token_id, 
                              dtype=torch.long, device=self.device)
        input_ids[0, :prompt_len] = inputs[0]
        
        current_position = prompt_len
        generated_tokens = []
        drafts_accepted = 0
        total_drafts = 0
        
        print(f"Starting generation from position {current_position}")
        
        while current_position < total_len - gamma:
            corrected_gamma = min(gamma, total_len - current_position - 1)
            
            # Send draft request to target server
            response = self.send_draft_request(input_ids, corrected_gamma, current_position)
            
            if response is None:
                print("Failed to get response from server, stopping generation")
                break
            
            # Process response
            accepted_count = response['accepted_count']
            accepted_tokens = response['accepted_tokens']
            next_token = response['next_token']
            
            # Update statistics
            drafts_accepted += accepted_count
            total_drafts += corrected_gamma
            
            # Update input_ids with accepted tokens
            for i, token in enumerate(accepted_tokens):
                input_ids[0, current_position + i] = token
                generated_tokens.append(token)
            
            # Add the additional token from target model
            input_ids[0, current_position + accepted_count] = next_token
            generated_tokens.append(next_token)
            
            current_position += accepted_count + 1
            
            print(f"Accepted {accepted_count}/{corrected_gamma} drafts, next token: {next_token}")
            
            # Check for end token
            if next_token == self.tokenizer.eos_token_id:
                break
        
        # Decode final result
        generated_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        acceptance_rate = drafts_accepted / total_drafts if total_drafts > 0 else 0
        
        print(f"\nGeneration complete!")
        print(f"Acceptance rate: {acceptance_rate:.2%}")
        print(f"Generated text: {generated_text}")
        
        return generated_text, acceptance_rate
    
    def close(self):
        """Close the UDP socket"""
        self.sock.close()

if __name__ == "__main__":
    # Initialize drafter client
    # Replace with your target server IP address
    SERVER_IP = "10.100.192.209"  # Your RTX 2090 device IP (powerful one)
    
    client = DrafterClient(SERVER_IP, device="cuda:0")  # GTX 1060
    
    try:
        # Test generation
        prompt = "The quick brown fox"
        result, acceptance_rate = client.speculative_generate(
            prompt, 
            max_gen_len=30, 
            gamma=4
        )
        
        print(f"\nFinal result: {result}")
        print(f"Final acceptance rate: {acceptance_rate:.2%}")
        
    except Exception as e:
        print(f"Error: {e}")
    finally:
        client.close()
        print("Client closed.")

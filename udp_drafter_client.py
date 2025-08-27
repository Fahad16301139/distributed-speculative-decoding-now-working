import socket
import pickle
import torch
import time
from transformers import AutoTokenizer, AutoModelForCausalLM
from utils.logits_processor import GreedyProcessor

class DrafterClient:
    def __init__(self, server_address, server_port=5001, device="cuda:0"):
        self.server_address = (server_address, server_port)
        self.device = device
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)
        self.sock.settimeout(10.0)
        
        # Load drafter model
        self.tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-small")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.drafter = AutoModelForCausalLM.from_pretrained(
            "microsoft/DialoGPT-small",
            device_map=device,
            torch_dtype=torch.float16,
            use_safetensors=True
        )
        self.drafter.eval()
        self.logits_processor = GreedyProcessor()
    
    def generate_drafts(self, input_ids, gamma=4, current_position=0):
        """Generate gamma draft tokens using proper speculative decoding"""
        drafts = []
        vocabulary_size = self.drafter.config.vocab_size
        q = torch.zeros((1, gamma, vocabulary_size), device=self.device)
        drafter_cache = None
        
        with torch.no_grad():
            for k in range(gamma):
                Mq = self.drafter(
                    input_ids=input_ids[..., :current_position + k],
                    past_key_values=drafter_cache,
                    use_cache=True,
                )
                drafter_cache = Mq.past_key_values
                
                draft_logits = Mq.logits[..., -1, :]
                draft_probs = self.logits_processor(draft_logits)
                q[0, k] = draft_probs
                xi = self.logits_processor.sample(draft_probs)
                
                drafts.append(xi.item())
                input_ids[0, current_position + k] = xi
        
        return drafts, q.cpu().numpy()
    
    def send_draft_request(self, input_ids, gamma, current_position, drafts=None, q_probs=None):
        """Send draft generation request to target server"""
        try:
            if drafts is None:
                drafts, q_probs = self.generate_drafts(input_ids, gamma, current_position)
            
            # Only send essential data to keep packet small
            request_data = {
                'type': 'draft_verification',
                'input_ids': input_ids[..., :current_position + gamma].cpu().tolist(),
                'drafts': drafts,
                'current_position': current_position,
                'gamma': gamma
            }
            print(f"printing...................................({request_data}")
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
        
        while current_position < total_len - gamma:
            corrected_gamma = min(gamma, total_len - current_position - 1)
            
            drafts, q_probs = self.generate_drafts(input_ids, corrected_gamma, current_position)
            print(drafts)
            
            response = self.send_draft_request(input_ids, corrected_gamma, current_position, drafts, q_probs)
            print(f"DEBUG: Got response: {response}")
            
            if response is None:
                print("Failed to get response from server, stopping generation")
                break
            
            accepted_count = response.get('accepted_count', 0)
            accepted_tokens = drafts[:accepted_count]
            next_token = response['next_token']
            
            drafts_accepted += accepted_count
            total_drafts += corrected_gamma
            
            for i, token in enumerate(accepted_tokens):
                input_ids[0, current_position + i] = token
                generated_tokens.append(token)
            
            input_ids[0, current_position + accepted_count] = next_token
            generated_tokens.append(next_token)
            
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
    
    client = DrafterClient(SERVER_IP, server_port=5001, device="cuda:0")
    
    try:
        prompt = "The quick brown fox"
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

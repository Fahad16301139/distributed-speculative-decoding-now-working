import torch
import socket
import pickle
from transformers import AutoTokenizer, AutoModelForCausalLM
from utils.logits_processor import GreedyProcessor

def max_fn(x):
    """Max function from original speculative_decoding.py"""
    x_max = torch.where(x > 0, x, torch.zeros_like(x))
    x_max_sum = torch.sum(x_max, dim=-1, keepdim=True)
    return x_max / x_max_sum

class SimpleTargetServer:
    def __init__(self, port=12345):
        self.port = port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(('', port))
        
        # Load target model
        print("Loading target model...")
        self.tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-small")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.target = AutoModelForCausalLM.from_pretrained(
            "microsoft/DialoGPT-medium",  # Larger model
            torch_dtype=torch.float16,
            use_safetensors=True
        )
        self.logits_processor = GreedyProcessor()
        print("Target server ready!")
        
    def verify_drafts(self, input_ids, drafts, current_position):
        """Verify drafts (from original lines 128-149)"""
        corrected_gamma = len(drafts)
        
        # Add drafts to input_ids
        for i, draft in enumerate(drafts):
            input_ids[0, current_position + i] = draft
            
        # Run target model (original line 129-136)
        Mp = self.target(
            input_ids=input_ids[..., :current_position + corrected_gamma],
            use_cache=False,
        )
        
        # Get target probabilities for draft positions
        draft_logits = Mp.logits[..., current_position - 1:current_position + corrected_gamma - 1, :]
        p = self.logits_processor(draft_logits)
        
        # Rejection sampling (original lines 138-149)
        r = torch.rand(corrected_gamma)
        n_accepted = corrected_gamma
        
        for i in range(corrected_gamma):
            # Simplified rejection sampling - accept if random < probability
            if r[i] > p[0, i, drafts[i]]:  # Simplified version
                n_accepted = i
                break
        
        # Generate next token (original lines 158-171)
        if n_accepted == corrected_gamma:
            # All drafts accepted, use next position
            next_token_logits = Mp.logits[..., current_position + corrected_gamma - 1, :]
        else:
            # Some rejected, use rejection position
            next_token_logits = p[..., n_accepted, :]
            
        next_token_probs = self.logits_processor(next_token_logits)
        next_token = self.logits_processor.sample(next_token_probs)
        
        return n_accepted, next_token.item()
    
    def handle_request(self, data, client_address):
        """Handle draft verification request"""
        try:
            request = pickle.loads(data)
            
            if request['type'] == 'draft_verification':
                # Extract data
                input_ids = torch.tensor(request['input_ids'], dtype=torch.long)
                drafts = request['drafts']
                current_position = request['current_position']
                
                print(f"Verifying {len(drafts)} drafts at position {current_position}")
                
                # Verify drafts
                n_accepted, next_token = self.verify_drafts(input_ids, drafts, current_position)
                
                # Send response
                response = {
                    'type': 'verification_result',
                    'n_accepted': n_accepted,
                    'next_token': next_token
                }
                
                response_data = pickle.dumps(response)
                self.sock.sendto(response_data, client_address)
                
                print(f"Sent result: {n_accepted}/{len(drafts)} accepted, next_token: {next_token}")
                return True
                
        except Exception as e:
            print(f"Error: {e}")
            return False
    
    def run(self):
        """Main server loop"""
        print(f"Target server listening on port {self.port}...")
        
        try:
            while True:
                data, client_address = self.sock.recvfrom(8192)
                print(f"Request from {client_address}")
                self.handle_request(data, client_address)
                
        except KeyboardInterrupt:
            print("\nServer stopped")
        finally:
            self.sock.close()

if __name__ == "__main__":
    server = SimpleTargetServer()
    server.run()

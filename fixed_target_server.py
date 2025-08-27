import torch
import socket
import pickle
from transformers import AutoTokenizer, AutoModelForCausalLM
from utils.logits_processor import GreedyProcessor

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
            "microsoft/DialoGPT-medium",  # Larger model for target
            torch_dtype=torch.float16,
            use_safetensors=True
        )
        self.logits_processor = GreedyProcessor()
        print("Target server ready!")

    def verify_drafts(self, input_ids, drafts, current_position):
        """Verify drafts using target model"""
        corrected_gamma = len(drafts)
        
        # Add drafts to input_ids
        for i, draft in enumerate(drafts):
            input_ids[0, current_position + i] = draft
            
        # Run target model
        Mp = self.target(
            input_ids=input_ids[..., :current_position + corrected_gamma],
            use_cache=False,
        )
        
        # Simple acceptance: compare target predictions with drafts
        target_logits = Mp.logits[..., current_position - 1:current_position + corrected_gamma - 1, :]
        target_probs = self.logits_processor(target_logits)
        
        # Count accepted drafts
        n_accepted = 0
        for i in range(corrected_gamma):
            target_token = self.logits_processor.sample(target_probs[0, i, :])
            if target_token.item() == drafts[i]:
                n_accepted += 1
            else:
                break
        
        # Generate next token
        if n_accepted == corrected_gamma:
            next_token_logits = Mp.logits[..., current_position + corrected_gamma - 1, :]
        else:
            next_token_logits = target_probs[..., n_accepted, :]
            
        next_token = self.logits_processor.sample(next_token_logits)
        
        return n_accepted, next_token.item()

    def handle_request(self, data, client_address):
        """Handle draft verification request"""
        request = pickle.loads(data)
        
        # Extract data
        input_ids = torch.tensor(request['input_ids'], dtype=torch.long)
        drafts = request['drafts']
        current_position = request['current_position']
        
        print(f"Verifying {len(drafts)} drafts")
        
        # Verify drafts
        n_accepted, next_token = self.verify_drafts(input_ids, drafts, current_position)
        
        # Send response
        response = {'n_accepted': n_accepted, 'next_token': next_token}
        self.sock.sendto(pickle.dumps(response), client_address)
        
        print(f"Result: {n_accepted}/{len(drafts)} accepted")

    def run(self):
        print(f"Server listening on port {self.port}...")
        while True:
            data, client_address = self.sock.recvfrom(8192)
            print(f"Request from {client_address}")
            self.handle_request(data, client_address)

if __name__ == "__main__":
    server = SimpleTargetServer()
    server.run()

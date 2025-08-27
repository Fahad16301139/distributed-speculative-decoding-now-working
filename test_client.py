import torch
import socket
import pickle
from transformers import AutoTokenizer, AutoModelForCausalLM
from utils.logits_processor import GreedyProcessor

class SimpleDrafterClient:
    def __init__(self, server_ip="10.100.192.209", server_port=12345):
        self.server_address = (server_ip, server_port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(10.0)
        
        # Load drafter model
        print("Loading drafter model...")
        self.tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-small")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.drafter = AutoModelForCausalLM.from_pretrained(
            "microsoft/DialoGPT-small",
            torch_dtype=torch.float16,
            use_safetensors=True
        )
        self.logits_processor = GreedyProcessor()
        print("Drafter client ready!")

    def generate_drafts(self, input_ids, current_position, gamma=4):
        """Generate drafts locally"""
        corrected_gamma = min(gamma, input_ids.shape[1] - current_position - 1)
        drafter_cache = None
        drafts = []
        
        for k in range(corrected_gamma):
            Mq = self.drafter(
                input_ids=input_ids[..., :current_position + k],
                past_key_values=drafter_cache,
                use_cache=True,
            )
            drafter_cache = Mq.past_key_values
            
            draft_logits = Mq.logits[..., -1, :]
            draft_probs = self.logits_processor(draft_logits)
            xi = self.logits_processor.sample(draft_probs)
            input_ids[0, current_position + k] = xi
            drafts.append(xi.item())
            
        return drafts, corrected_gamma

    def send_drafts_for_verification(self, input_ids, current_position, drafts, gamma):
        request = {
            'type': 'draft_verification',
            'input_ids': input_ids[..., :current_position + gamma].tolist(),
            'drafts': drafts,
            'current_position': current_position,
            'gamma': gamma
        }
        
        data = pickle.dumps(request)
        self.sock.sendto(data, self.server_address)
        
        response_data, _ = self.sock.recvfrom(8192)
        response = pickle.loads(response_data)
        return response

    def simple_test(self):
        """Simple test of the speculative decoding"""
        print("\n=== SIMPLE SPECULATIVE DECODING TEST ===")
        
        # Create simple test input
        input_ids = torch.full((1, 20), self.tokenizer.pad_token_id, dtype=torch.long)
        input_ids[0, :4] = torch.tensor([1, 2, 3, 4])  # Simple test sequence
        current_position = 4
        
        print(f"Starting sequence: {input_ids[0, :current_position].tolist()}")
        
        # Generate drafts
        print("Generating drafts...")
        drafts, gamma = self.generate_drafts(input_ids, current_position)
        print(f"Generated {len(drafts)} drafts: {drafts}")
        
        # Send for verification
        print("Sending drafts to target server...")
        response = self.send_drafts_for_verification(input_ids, current_position, drafts, gamma)
        print(f"Response: {response}")
        
        n_accepted = response['n_accepted']
        next_token = response['next_token']
        
        print(f"✅ SUCCESS! Accepted {n_accepted}/{len(drafts)} drafts")
        print(f"Next token: {next_token}")
        print(f"Acceptance rate: {n_accepted/len(drafts)*100:.1f}%")
        
        return True

if __name__ == "__main__":
    client = SimpleDrafterClient()
    client.simple_test()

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
        self.tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-small")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.drafter = AutoModelForCausalLM.from_pretrained(
            "microsoft/DialoGPT-small",
            torch_dtype=torch.float16,
            use_safetensors=True
        )
        self.logits_processor = GreedyProcessor()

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

if __name__ == "__main__":
    client = SimpleDrafterClient()
    print("Client initialized!")

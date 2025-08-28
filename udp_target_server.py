import socket
import pickle
import torch
import time
import os
from transformers import AutoTokenizer, AutoModelForCausalLM
from utils.logits_processor import GreedyProcessor, NucleusProcessor
from huggingface_hub import login

class TargetServer:
    def __init__(self, port=5001, device="cuda:0", hf_token=None):
        """
        Target Server - Runs on RTX 2090
        Receives draft tokens and performs verification using Llama 3.2 3B target model
        """
        self.port = port
        self.device = device
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)  # Increase receive buffer
        self.sock.bind(('', port))
        
        # Authenticate with Hugging Face
        if hf_token:
            print("Authenticating with Hugging Face...")
            login(hf_token)
        elif os.getenv("HUGGING_FACE_HUB_TOKEN"):
            print("Using Hugging Face token from environment variable...")
            login(os.getenv("HUGGING_FACE_HUB_TOKEN"))
        else:
            print("No Hugging Face token provided. Trying to use cached credentials...")
        
        # Load target model (larger, slower model) - Official Meta Llama 3.2 3B
        print(f"Loading target model on {device}...")
        self.tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.target = AutoModelForCausalLM.from_pretrained(
            "meta-llama/Llama-3.2-3B-Instruct",  # Official Meta Llama 3.2 3B
            device_map=device,
            torch_dtype=torch.float16 if device != "cpu" else torch.float32,
            use_safetensors=True,  # Use safe tensor format to avoid security issues
            token=hf_token or os.getenv("HUGGING_FACE_HUB_TOKEN")  # Pass token for authentication
        )
        self.target.eval()
        
        # Logits processor
        self.logits_processor = GreedyProcessor()
        
        print(f"Target server listening on port {port}...")
        print("Target server initialized successfully!")
    
    def verify_drafts(self, input_ids, drafts, current_position, q_probs=None):
        """
        Verify draft tokens using target model
        This is where the parallel verification happens!
        """
        gamma = len(drafts)
        
        verification_input = input_ids.to(self.device)
        
        with torch.no_grad():
            # Run target model (same as original)
            Mp = self.target(
                input_ids=verification_input[..., :current_position + gamma],
                use_cache=False,
            )
            
            # Extract logits (same as original)
            draft_logits = Mp.logits[..., current_position - 1:current_position + gamma - 1, :]
            p = self.logits_processor(draft_logits)
            
            # Get drafter probabilities for specific drafted tokens
            if q_probs is not None:
                print(f"DEBUG: Received q_probs = {q_probs}")
                q_token_probs = torch.tensor(q_probs, device=self.device)  # [gamma] - probs for specific tokens
            else:
                print("DEBUG: No q_probs provided, using fallback")
                # Extract target probabilities for the specific drafted tokens as fallback
                q_token_probs = torch.zeros(gamma, device=self.device)
                for i in range(gamma):
                    token_id = verification_input[0, current_position + i].item()
                    q_token_probs[i] = p[0, i, token_id]
            
            # EXACT REJECTION SAMPLING FROM ORIGINAL
            r = torch.rand(gamma, device=self.device)
            n = gamma
            
            print(f"DEBUG: r = {r}")
            print(f"DEBUG: q_token_probs = {q_token_probs}")
            print(f"DEBUG: verification_input tokens = {verification_input[0, current_position:current_position + gamma]}")
            
            for i in range(gamma):
                token_id = verification_input[0, current_position + i].item()
                p_token_prob = p[0, i, token_id].item()  # Target model probability for this token
                q_token_prob = q_token_probs[i].item()   # Drafter model probability for this token
                
                fraction_val = p_token_prob / q_token_prob if q_token_prob > 0 else 1.0
                r_val = r[i].item()
                
                print(f"DEBUG: i={i}, token={token_id}, p={p_token_prob:.4f}, q={q_token_prob:.4f}, r={r_val:.4f}, fraction={fraction_val:.4f}, accept={r_val <= fraction_val}")
                
                if r[i] > fraction_val:
                    n = i
                    print(f"DEBUG: REJECTED at position {i}")
                    break
            
            print(f"DEBUG: Final accepted count = {n}/{gamma}")
            
            accepted_count = n
            accepted_tokens = drafts[:n]
            
            # Generate next token (same as original)
            if n == gamma:
                p_p = Mp.logits[..., current_position + gamma - 1, :]
                p_p = self.logits_processor(p_p)
            else:
                # Max function for rejected drafts - reconstruct sparse q distribution
                def max_fn(x):
                    x_max = torch.where(x > 0, x, torch.zeros_like(x))
                    x_max_sum = torch.sum(x_max, dim=-1, keepdim=True)
                    return x_max / x_max_sum
                
                # Create sparse q distribution for position n
                rejected_token_id = verification_input[0, current_position + n].item()
                q_sparse = torch.zeros_like(p[0, n, :])  # Fix: Remove batch dimension
                if n < len(q_token_probs):
                    q_sparse[rejected_token_id] = q_token_probs[n]
                
                p_p = max_fn(p[0, n, :] - q_sparse)
            
            next_token = self.logits_processor.sample(p_p).item()
            return accepted_count, accepted_tokens, next_token
    
    def handle_request(self, data, client_address):
        """Handle incoming draft verification request"""
        try:
            request = pickle.loads(data)
            
            if request['type'] == 'draft_verification':
                # Extract request data
                input_ids = torch.tensor(request['input_ids'], device=self.device)
                drafts = request['drafts']
                current_position = request['current_position']
                q_probs = request.get('q_probs', None)  # Get drafter probabilities if available
                
                print(f"Received {len(drafts)} drafts for verification at position {current_position}")
                
                # Perform verification
                start_time = time.time()
                accepted_count, accepted_tokens, next_token = self.verify_drafts(
                    input_ids, drafts, current_position, q_probs
                )
                verification_time = time.time() - start_time
                
                print(f"Verification complete: {accepted_count}/{len(drafts)} accepted in {verification_time:.3f}s")
                
                # Prepare response
                response = {
                    'type': 'verification_result',
                    'accepted_count': accepted_count,
                    'accepted_tokens': accepted_tokens,
                    'next_token': next_token,
                    'verification_time': verification_time,
                    'timestamp': time.time()
                }
                
                # Send response
                response_data = pickle.dumps(response)
                self.sock.sendto(response_data, client_address)
                
                return True
                
        except Exception as e:
            print(f"Error handling request: {e}")
            # Send error response
            error_response = {
                'type': 'error',
                'message': str(e),
                'timestamp': time.time()
            }
            error_data = pickle.dumps(error_response)
            self.sock.sendto(error_data, client_address)
            return False
    
    def run(self):
        """Main server loop"""
        print("Target server running... Waiting for draft requests...")
        
        try:
            while True:
                # Wait for incoming request
                data, client_address = self.sock.recvfrom(65536)  # Increased buffer size
                print(f"\nReceived request from {client_address}")
                
                # Handle the request
                success = self.handle_request(data, client_address)
                
                if success:
                    print(f"Successfully handled request from {client_address}")
                else:
                    print(f"Failed to handle request from {client_address}")
                    
        except KeyboardInterrupt:
            print("\nServer interrupted by user")
        except Exception as e:
            print(f"Server error: {e}")
        finally:
            self.close()
    
    def close(self):
        """Close the UDP socket"""
        self.sock.close()
        print("Server socket closed")

if __name__ == "__main__":
    # Initialize target server on L40s
    server = TargetServer(port=5001, device="cuda:0")  # Port must match client
    
    try:
        server.run()
    except Exception as e:
        print(f"Server startup error: {e}")
    finally:
        server.close()


import socket
import pickle
import torch
import time
from transformers import AutoTokenizer, AutoModelForCausalLM
from utils.logits_processor import GreedyProcessor, NucleusProcessor

class TargetServer:
    def __init__(self, port=12345, device="cuda:0"):
        """
        Target Server - Runs on RTX 2090
        Receives draft tokens and performs verification using target model
        """
        self.port = port
        self.device = device
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(('', port))
        
        # Load target model (larger, slower model)
        print(f"Loading target model on {device}...")
        self.tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")
        self.target = AutoModelForCausalLM.from_pretrained(
            "meta-llama/Llama-3.2-3B-Instruct",
            device_map=device,
            torch_dtype=torch.float16
        )
        self.target.eval()
        
        # Logits processor
        self.logits_processor = GreedyProcessor()
        
        print(f"Target server listening on port {port}...")
        print("Target server initialized successfully!")
    
    def verify_drafts(self, input_ids, drafts, current_position):
        """
        Verify draft tokens using target model
        This is where the parallel verification happens!
        """
        gamma = len(drafts)
        
        # Create input tensor with drafts
        verification_input = input_ids.clone().to(self.device)
        for i, draft_token in enumerate(drafts):
            verification_input[0, current_position + i] = draft_token
        
        with torch.no_grad():
            # THIS IS THE KEY PARALLEL VERIFICATION STEP!
            # Single forward pass through target model for all draft tokens
            outputs = self.target(
                input_ids=verification_input[..., :current_position + gamma],
                use_cache=False,
            )
            
            # Extract logits for verification positions
            # This gets logits for positions that correspond to our draft tokens
            draft_logits = outputs.logits[..., current_position - 1:current_position + gamma - 1, :]
            target_probs = self.logits_processor(draft_logits)
            
            # Verification loop - check each draft against target prediction
            accepted_count = 0
            accepted_tokens = []
            
            for i in range(gamma):
                # Sample what target model would predict
                target_prediction = self.logits_processor.sample(target_probs[0, i, :])
                
                # Compare with draft token
                if target_prediction.item() == drafts[i]:
                    # Draft accepted!
                    accepted_count += 1
                    accepted_tokens.append(drafts[i])
                else:
                    # Draft rejected, stop here
                    break
            
            # Generate one additional token from target model
            if accepted_count == gamma:
                # All drafts accepted, use last position for next token
                next_token_logits = outputs.logits[..., current_position + gamma - 1, :]
            else:
                # Some drafts rejected, use rejection position for next token
                next_token_logits = target_probs[..., accepted_count, :]
            
            next_token_probs = self.logits_processor(next_token_logits)
            next_token = self.logits_processor.sample(next_token_probs)
            
            return accepted_count, accepted_tokens, next_token.item()
    
    def handle_request(self, data, client_address):
        """Handle incoming draft verification request"""
        try:
            request = pickle.loads(data)
            
            if request['type'] == 'draft_verification':
                # Extract request data
                input_ids = torch.tensor(request['input_ids'], device=self.device)
                drafts = request['drafts']
                current_position = request['current_position']
                
                print(f"Received {len(drafts)} drafts for verification at position {current_position}")
                
                # Perform verification
                start_time = time.time()
                accepted_count, accepted_tokens, next_token = self.verify_drafts(
                    input_ids, drafts, current_position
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
                data, client_address = self.sock.recvfrom(8192)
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
    # Initialize target server on RTX 2090
    server = TargetServer(port=12345, device="cuda:0")  # RTX 2090
    
    try:
        server.run()
    except Exception as e:
        print(f"Server startup error: {e}")
    finally:
        server.close()


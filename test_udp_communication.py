#!/usr/bin/env python3
"""
Simple test script to verify UDP communication between devices
Run this before running the full speculative decoding system
"""

import socket
import pickle
import time
import torch

def test_udp_connection(server_ip, server_port=12345):
    """Test basic UDP communication"""
    print("Testing UDP connection...")
    
    # Create UDP socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(5.0)
    
    try:
        # Test message
        test_data = {
            'type': 'connection_test',
            'message': 'Hello from drafter client!',
            'timestamp': time.time(),
            'device_info': {
                'cuda_available': torch.cuda.is_available(),
                'cuda_device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
                'current_device': torch.cuda.current_device() if torch.cuda.is_available() else None
            }
        }
        
        # Serialize and send
        serialized_data = pickle.dumps(test_data)
        server_address = (server_ip, server_port)
        
        print(f"Sending test message to {server_address}...")
        sock.sendto(serialized_data, server_address)
        
        # Wait for response
        print("Waiting for response...")
        response_data, server = sock.recvfrom(4096)
        response = pickle.loads(response_data)
        
        print(f"✓ Connection successful!")
        print(f"Response from server: {response}")
        
        return True
        
    except socket.timeout:
        print("✗ Connection timeout - server not responding")
        return False
    except Exception as e:
        print(f"✗ Connection error: {e}")
        return False
    finally:
        sock.close()

def test_large_data_transfer(server_ip, server_port=12345):
    """Test transferring larger data (simulating draft tokens)"""
    print("\nTesting large data transfer...")
    
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(10.0)
    
    try:
        # Simulate draft data
        import numpy as np
        
        fake_input_ids = torch.randint(0, 32000, (1, 100)).tolist()
        fake_drafts = [1234, 5678, 9012, 3456]  # 4 draft tokens
        fake_probs = [np.random.rand(32000).astype(np.float32) for _ in range(4)]
        
        test_data = {
            'type': 'draft_verification',
            'input_ids': fake_input_ids,
            'drafts': fake_drafts,
            'draft_probs': fake_probs,
            'current_position': 50,
            'gamma': 4,
            'timestamp': time.time()
        }
        
        # Serialize and check size
        serialized_data = pickle.dumps(test_data)
        data_size = len(serialized_data)
        print(f"Data size: {data_size} bytes ({data_size/1024:.1f} KB)")
        
        # Send large data
        server_address = (server_ip, server_port)
        print(f"Sending large data to {server_address}...")
        sock.sendto(serialized_data, server_address)
        
        # Wait for response
        print("Waiting for large data response...")
        response_data, server = sock.recvfrom(8192)
        response = pickle.loads(response_data)
        
        print(f"✓ Large data transfer successful!")
        print(f"Response type: {response.get('type', 'unknown')}")
        
        return True
        
    except socket.timeout:
        print("✗ Large data transfer timeout")
        return False
    except Exception as e:
        print(f"✗ Large data transfer error: {e}")
        return False
    finally:
        sock.close()

def main():
    """Main test function"""
    print("=" * 50)
    print("UDP Communication Test")
    print("=" * 50)
    
    # Server configuration
    SERVER_IP = "10.100.192.209"  # Your RTX 2090 device IP (powerful one)
    SERVER_PORT = 12345
    
    print(f"Testing connection to {SERVER_IP}:{SERVER_PORT}")
    print(f"Make sure the target server is running on the RTX 2090 device!")
    print()
    
    # Test 1: Basic connection
    success1 = test_udp_connection(SERVER_IP, SERVER_PORT)
    
    if success1:
        # Test 2: Large data transfer
        success2 = test_large_data_transfer(SERVER_IP, SERVER_PORT)
        
        if success2:
            print("\n✓ All tests passed! Ready for speculative decoding.")
        else:
            print("\n✗ Large data transfer failed.")
    else:
        print("\n✗ Basic connection failed. Check server status.")
    
    print("\n" + "=" * 50)

if __name__ == "__main__":
    main()

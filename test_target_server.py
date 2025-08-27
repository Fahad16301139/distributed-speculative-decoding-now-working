#!/usr/bin/env python3
"""
Test the target server with a simple pickled message
"""
import socket
import pickle
import time

# Send a simple test to the target server
target_ip = "10.100.192.209"  # RTX 2090
target_port = 12345

print(f"Testing target server at {target_ip}:{target_port}")

# Create socket
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.settimeout(5.0)

# Send simple test message (same format as target server expects)
test_data = {
    'type': 'simple_test',
    'message': 'Hello from test script!',
    'timestamp': time.time()
}

try:
    # Send test message
    data = pickle.dumps(test_data)
    print(f"Sending test message ({len(data)} bytes)...")
    sock.sendto(data, (target_ip, target_port))
    
    # Wait for response
    print("Waiting for response...")
    response_data, server = sock.recvfrom(1024)
    response = pickle.loads(response_data)
    
    print(f"✅ SUCCESS! Got response: {response}")
    
except socket.timeout:
    print("❌ TIMEOUT - Server not responding")
except Exception as e:
    print(f"❌ ERROR: {e}")
finally:
    sock.close()

import socket
import pickle
import torch

# Test sending the EXACT same format as the drafter client
server_ip = "10.100.192.209"
server_port = 12345

# Create the EXACT same request as the drafter client
request = {
    'type': 'draft_verification',
    'input_ids': [[1, 2, 3, 4, 5633, 50256, 40, 1101]],  # Same format as client
    'drafts': [5633, 50256, 40, 1101],
    'current_position': 4,
    'gamma': 4
}

print(f"Testing exact client format to {server_ip}:{server_port}")

# Send request
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.settimeout(5.0)

data = pickle.dumps(request)
print(f"📤 Sending {len(data)} bytes...")

try:
    sock.sendto(data, (server_ip, server_port))
    print("📤 Data sent, waiting for response...")
    
    response_data, _ = sock.recvfrom(8192)
    response = pickle.loads(response_data)
    print(f"✅ SUCCESS! Response: {response}")
    
except Exception as e:
    print(f"❌ ERROR: {e}")
finally:
    sock.close()

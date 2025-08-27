import socket

# Simple UDP receiver
server_ip = '0.0.0.0'  # Listen on all interfaces
server_port = 9999      # Simple test port

print(f"Starting simple UDP receiver on {server_ip}:{server_port}")

# Create socket and bind
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind((server_ip, server_port))

print("Waiting for messages...")

try:
    while True:
        data, addr = sock.recvfrom(1024)
        print(f"Received from {addr}: {data.decode()}")
        
except KeyboardInterrupt:
    print("\nStopping receiver...")
    sock.close()

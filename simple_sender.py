import socket

# Simple UDP sender
target_ip = '10.100.192.209' # GTX 1060 IP
target_port = 9999       # Target server port

print(f"Sending message to {target_ip}:{target_port}")

# Create socket
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# Send simple message
message = "Hello from RTX 2090!"
sock.sendto(message.encode(), (target_ip, target_port))

print(f"Sent: {message}")
sock.close()

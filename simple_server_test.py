#!/usr/bin/env python3
import socket

def run_simple_server():
    """Simple UDP server for testing connectivity"""
    port = 8888
    
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(('', port))
    
    print(f"Simple UDP server listening on port {port}")
    print("Waiting for messages...")
    
    while True:
        try:
            data, client_address = sock.recvfrom(1024)
            message = data.decode('utf-8')
            print(f"📥 Received from {client_address}: {message}")
            
            # Send response
            response = f"Echo from RTX 2090: {message}"
            sock.sendto(response.encode('utf-8'), client_address)
            print(f"📤 Sent response to {client_address}")
            
        except KeyboardInterrupt:
            print("\nServer stopped")
            break
        except Exception as e:
            print(f"Error: {e}")
    
    sock.close()

if __name__ == "__main__":
    run_simple_server()
#!/usr/bin/env python3
import socket
import pickle
import time

def test_socket_send():
    """Test if socket actually sends data"""
    server_ip = "10.100.192.209"
    server_port = 8888
    
    print(f"Creating UDP socket...")
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(5.0)
    
    # Test data
    test_data = {
        'type': 'test_message',
        'message': 'hello from socket debug',
        'timestamp': time.time()
    }
    
    try:
        # Serialize
        serialized = pickle.dumps(test_data)
        print(f"Serialized data: {len(serialized)} bytes")
        
        # Send
        print(f"Sending to {server_ip}:{server_port}...")
        bytes_sent = sock.sendto(serialized, (server_ip, server_port))
        print(f"sendto() returned: {bytes_sent} bytes")
        
        # Try to receive (will timeout if no server)
        print("Waiting for response...")
        try:
            response_data, addr = sock.recvfrom(1024)
            print(f"Got response from {addr}: {response_data}")
        except socket.timeout:
            print("Timeout - no response received")
            
    except Exception as e:
        print(f"Socket error: {e}")
    finally:
        sock.close()
        print("Socket closed")

if __name__ == "__main__":
    test_socket_send()

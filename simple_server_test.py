#!/usr/bin/env python3
"""
Simple server test script to work with dp_server.py
This responds to basic UDP messages for testing
"""

import socket
import pickle
import time

def create_simple_server(port=12345):
    """Create a simple UDP server for testing"""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(('', port))
    
    print(f"Simple test server listening on port {port}...")
    print("Waiting for messages...")
    
    try:
        while True:
            # Receive message
            data, client_address = sock.recvfrom(8192)
            print(f"\nReceived message from {client_address}")
            
            try:
                # Try to deserialize
                request = pickle.loads(data)
                print(f"Message type: {request.get('type', 'unknown')}")
                print(f"Message content: {request}")
                
                # Create response based on message type
                if request.get('type') == 'connection_test':
                    response = {
                        'type': 'connection_response',
                        'status': 'success',
                        'message': 'Hello from server!',
                        'server_time': time.time(),
                        'echo': request.get('message', '')
                    }
                elif request.get('type') == 'draft_verification':
                    # Simulate verification response
                    drafts = request.get('drafts', [])
                    response = {
                        'type': 'verification_result',
                        'accepted_count': len(drafts) // 2,  # Accept half the drafts
                        'accepted_tokens': drafts[:len(drafts)//2],
                        'next_token': 12345,  # Dummy next token
                        'verification_time': 0.001,
                        'timestamp': time.time()
                    }
                else:
                    response = {
                        'type': 'unknown_response',
                        'status': 'unknown_message_type',
                        'timestamp': time.time()
                    }
                
                # Send response
                response_data = pickle.dumps(response)
                sock.sendto(response_data, client_address)
                print(f"Sent response to {client_address}")
                
            except Exception as e:
                print(f"Error processing message: {e}")
                # Send error response
                error_response = {
                    'type': 'error',
                    'message': str(e),
                    'timestamp': time.time()
                }
                error_data = pickle.dumps(error_response)
                sock.sendto(error_data, client_address)
                
    except KeyboardInterrupt:
        print("\nServer interrupted by user")
    finally:
        sock.close()
        print("Server socket closed")

if __name__ == "__main__":
    create_simple_server(port=12345)


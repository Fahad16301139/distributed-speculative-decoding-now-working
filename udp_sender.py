import socket
import pickle
import sys
import time

def send_udp_message(message, target_ip, target_port, use_pickle=False):
    """Send a UDP message to the specified target"""
    try:
        # Create a UDP socket
        client_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        
        if use_pickle:
            # Send pickled message
            serialized_message = pickle.dumps(message)
            client_socket.sendto(serialized_message, (target_ip, target_port))
            print(f"Sent pickled message to {target_ip}:{target_port}")
        else:
            # Send plain text message
            client_socket.sendto(message.encode(), (target_ip, target_port))
            print(f"Sent message: '{message}' to {target_ip}:{target_port}")
        
        # Close the socket
        client_socket.close()
        return True
        
    except Exception as e:
        print(f"Error sending message: {e}")
        return False

def send_pickled_test_message(target_ip, target_port):
    """Send a test pickled message to the target server"""
    message_data = {
        'type': 'simple_test',
        'message': 'Hello from UDP sender test!',
        'timestamp': time.time()
    }
    
    try:
        # Create a UDP socket
        client_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        
        # Pickle and send the message
        serialized_message = pickle.dumps(message_data)
        client_socket.sendto(serialized_message, (target_ip, target_port))
        
        print(f"Pickled message sent to {target_ip}:{target_port}")
        print(f"Message type: {message_data['type']}")
        print(f"Message content: {message_data['message']}")
        print(f"Message size: {len(serialized_message)} bytes")
        
        # Close the client socket
        client_socket.close()tex
        return True
        
    except Exception as e:
        print(f"Error sending pickled message: {e}")
        return False

def interactive_sender(target_ip, target_port):
    """Interactive mode for sending multiple messages"""
    print(f"UDP Sender - Target: {target_ip}:{target_port}")
    print("Commands:")
    print("  'text <message>' - Send plain text message")
    print("  'pickle <message>' - Send pickled message")
    print("  'test' - Send test pickled message")
    print("  'quit' - Exit")
    
    try:
        while True:
            command = input("> ").strip()
            if command.lower() == 'quit':
                break
            elif command.lower() == 'test':
                send_pickled_test_message(target_ip, target_port)
            elif command.startswith('text '):
                message = command[5:]  # Remove 'text ' prefix
                if message.strip():
                    send_udp_message(message, target_ip, target_port, use_pickle=False)
            elif command.startswith('pickle '):
                message = command[7:]  # Remove 'pickle ' prefix
                if message.strip():
                    message_data = {
                        'type': 'user_message',
                        'message': message,
                        'timestamp': time.time()
                    }
                    send_udp_message(message_data, target_ip, target_port, use_pickle=True)
            elif command.strip():
                print("Invalid command. Use 'text <message>', 'pickle <message>', 'test', or 'quit'")
    except KeyboardInterrupt:
        print("\nExiting...")

if __name__ == "__main__":
    # Default values
    target_ip = "10.100.192.209"  # RTX 2090 server IP
    target_port = 12345  # Target server port
    
    # Allow command line arguments
    if len(sys.argv) >= 2:
        target_ip = sys.argv[1]
    if len(sys.argv) >= 3:
        target_port = int(sys.argv[2])
    
    print(f"UDP Sender initialized for {target_ip}:{target_port}")
    print("Usage: python udp_sender.py [target_ip] [target_port]")
    print("Example: python udp_sender.py 10.100.192.209 9999")
    print()
    
    # Test single pickled message
    print("Sending test pickled message...")
    send_pickled_test_message(target_ip, target_port)
    
    # Interactive mode
    print("\nEntering interactive mode...")
    interactive_sender(target_ip, target_port)

import Jetson.GPIO as GPIO
import time

# Use physical board pin numbering
RELAY_PIN = 12

def setup():
    # Set pin numbering to match the physical 40-pin layout
    GPIO.setmode(GPIO.BOARD)
    GPIO.setwarnings(False)
    
    # Configure Pin 12 as an output and initialize it to LOW (off)
    GPIO.setup(RELAY_PIN, GPIO.OUT, initial=GPIO.LOW)

def run_blink():
    print("Starting 1-second relay blink. Press Ctrl+C to stop.")
    try:
        while True:
            GPIO.output(RELAY_PIN, GPIO.HIGH)
            print("Relay ON")
            time.sleep(3)
            
            GPIO.output(RELAY_PIN, GPIO.LOW)
            print("Relay OFF")
            time.sleep(3)
            
    except KeyboardInterrupt:
        print("\nStopping blink...")
    finally:
        # Safely release the GPIO pin back to the system
        GPIO.cleanup()

if __name__ == "__main__":
    setup()
    run_blink()

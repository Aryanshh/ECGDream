/*
  AD8232 ECG Sensor - Simple Reader for Python Dream Visualizer
  
  Connections:
  - AD8232 3.3V -> Arduino 3.3V
  - AD8232 GND -> Arduino GND
  - AD8232 OUTPUT -> Arduino A0
  - AD8232 LO+ -> Arduino D10
  - AD8232 LO- -> Arduino D11
  
  Output:
  - Serial string per line containing analog value (0-1023)
  - Example: "512"
*/

const int SENSOR_PIN = A0;
const int LO_PLUS = 10;
const int LO_MINUS = 11;

void setup() {
  // Initialize Serial communication at higher baud rate for faster streaming
  Serial.begin(115200); 
  
  // Setup leads-off detection pins
  pinMode(LO_PLUS, INPUT);
  pinMode(LO_MINUS, INPUT);
}

void loop() {
  // Check for leads off condition
  if((digitalRead(LO_PLUS) == 1) || (digitalRead(LO_MINUS) == 1)){
    Serial.println("!"); // Indicate leads off or noise
  }
  else{
    // Read analog value
    int sensorValue = analogRead(SENSOR_PIN);
    
    // Print to Serial
    Serial.println(sensorValue);
  }
  
  // Small delay for rough sampling rate control
  // ~200-250Hz roughly (4-5ms delay)
  // Removing delay maximizes sampling rate, but can overwhelm serial buffer if too fast
  delay(4); 
}

import scipy.io

try:
    mat = scipy.io.loadmat(r"C:\Users\aryan\Downloads\DREAMER.mat")
    dreamer = mat['DREAMER'][0, 0]
    data = dreamer['Data'][0]
    
    with open('dreamer_keys.txt', 'w') as f:
        f.write("DREAMER fields: " + str(dreamer.dtype.names) + "\n")
        f.write("Data fields: " + str(data[0].dtype.names) + "\n")
        
        # Check if Score exists
        if 'Score' in data[0].dtype.names:
            f.write("Score fields: " + str(data[0]['Score'][0, 0].dtype.names) + "\n")
            
        # Maybe 'Emotion'?
        for key in data[0].dtype.names:
            f.write(f"Key {key} -> {data[0][key].dtype.names if hasattr(data[0][key], 'dtype') and data[0][key].dtype.names else 'No subfields'}\n")
            
except Exception as e:
    with open('dreamer_keys.txt', 'w') as f:
        f.write(f"Error: {e}")

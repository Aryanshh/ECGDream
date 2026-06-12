import scipy.io
import inspect

try:
    mat = scipy.io.loadmat(r"C:\Users\aryan\Downloads\DREAMER.mat")
    dreamer = mat['DREAMER'][0, 0]
    print("DREAMER fields:", dreamer.dtype.names)
    
    data = dreamer['Data'][0]
    print("Data element fields:", data[0].dtype.names)
    
    if 'Score' in data[0].dtype.names:
        score = data[0]['Score'][0, 0]
        print("Score fields:", score.dtype.names)
    else:
        print("Score field not found in data[0]")
        
    print("Successfully probed DREAMER.")
except Exception as e:
    print(f"Error: {e}")

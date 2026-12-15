import numpy as np
import math
import sys
import wave


'''


This project is diveded into three stages: analysis, processing, and synthesis


'''



np.set_printoptions(suppress=True)


def fft(x):
    """
    A recursive implementation of 
    the 1D Cooley-Tukey FFT, the 
    input should have a length of 
    power of 2. 
    """
    N = len(x)
    
    if N == 1:
        return x
    else:
        X_even = fft(x[::2])
        X_odd = fft(x[1::2])
        factor = \
          np.exp(-2j*np.pi*np.arange(N)/ N)
        
        X = np.concatenate(\
            [X_even+factor[:int(N/2)]*X_odd,
             X_even+factor[int(N/2):]*X_odd])
        return X
        
        
def ifft(x, _top=True):
    """
    A recursive implementation of 
    the 1D Cooley-Tukey FFT, the 
    input should have a length of 
    power of 2. 
    """
    N = len(x)
    
    if N == 1:
        return x
    else:
        X_even = ifft(x[::2], _top=False)
        X_odd = ifft(x[1::2], _top=False)
        factor = \
          np.exp(2j*np.pi*np.arange(N)/ N)
        
        X = np.concatenate(\
            [X_even+factor[:int(N/2)]*X_odd,
             X_even+factor[int(N/2):]*X_odd])
    
    if not _top:    
        return X
    
    else:
        return (X/N).real
        
#The following parts are written by the team

# the frame (N) need to be a power of 2 because of the algorithm used in the fft function
N = 1024

def hanning(x):
    out = []
    for i in range(x):
        out.append(0.5-0.5 * math.cos((2 * math.pi * i)/x))
    return out

H = N // 4 #hope size



def stft(signal, N, H):
    window = hanning(N)
    
    l = len(signal)
    
    
    #This if-else condition is just to know how many zeros to add to the original signal to make it a multiple of N / 4 (the hop size) so that the total segments is an integer
    if (l < N):
        pad = N - l
    else:
        left = (l - N) % H
        if (left == 0):
            pad = 0
        else:
            pad = H - left
    
    pad = pad * [0.0]
    
    signal = list(signal) + pad
    
    total_segments = (len(signal)-N) // H+1
    
    result = []
    
    for i in range(total_segments):
        current_hop = H * i
        segment = signal[current_hop:current_hop+N]
        segment = [x*y for x, y in zip(window, segment)]
        freq_dom = fft(segment)
        result.append(freq_dom)
    
    return result


def istft(segments, N, H):
    window = hanning(N)
    segments_len = len(segments)
    
    
    #since there's a 75% overlap between the segments (768) each segment holds only 256 of the samples that aren't overlapping with anything. So we move by H (256) and the last
    #frame is the additional 1024 (N)
    
    out_len = N + (segments_len-1)*H
    
    
    #this is needed to access a specific index inside the output later and change (add) its value to that of the time domain signal
    output = [0.0] * out_len
    
    for i, freq_dom in enumerate(segments):
        time_dom = ifft(freq_dom)
        for n in range(N):
            time_dom[n] = time_dom[n].real * window[n]
            #this just looks like a complicated way to access a specific index. first we access the segment that we need, that's what the i is for and then we multiply it by H
            #since every segment is offset by H from the previous one. then to reach a specific index inside the frame we just add n 
            output[i*H+n] += time_dom[n]
    
    
    #apparently multipling the original sample by the han window twice increase the magnitude by 1.5. This is just reverting it back to normal (technically multipling the han
    #window shrinks the sample but since there are overlapping segments (one sample is part of 4 frames) we end with a higher magnitude)
    for j in range(out_len):
        output[j] /= 1.5
    
    return output


def phase_unwrapping(stft_result, N, H):
    
    shift_results = []
    
    
    for segment in range(1, len(stft_result)):
        
        current_segment = stft_result[segment]
        previous_segment = stft_result[segment-1]
        
        segment_shifts = []
        
        
        for sample in range(N):
            first_phase = math.atan2(previous_segment[sample].imag, previous_segment[sample].real)
            second_phase = math.atan2(current_segment[sample].imag, current_segment[sample].real)
            
            shift = second_phase - first_phase
            
            #the angle of a bin naturally change with every segment, that's the second equation (the 2 * pi * sample * H) which moves the angle through the sample and hop size
            #and dividing by N gives how many radians it move through one single sample
            shift = shift - (2.0 * math.pi * sample * H) / N
            
            
            while(shift > math.pi):
                shift -= 2 * math.pi
                
            while(shift < -math.pi):
                shift += 2 * math.pi
            
            actual_shift = (2.0 * math.pi * sample * H) / N + shift
            segment_shifts.append(actual_shift)
            
        shift_results.append(segment_shifts)
    
    return shift_results


#The processing stage starts with this function

def accumulate_interpolate(shift_results, stft_result, N, rate):
    
    synth_phase = []
    
    for n in range(N):
        synth_phase.append(math.atan2(stft_result[0][n].imag, stft_result[0][n].real))
        
    output_segments = []
    m = 0
    
    while True:
        t = m * rate
        i = int(t)
        if (i+1 >= len(stft_result)):
            break
        
        alpha = t - i 
        frame_a = stft_result[i]
        frame_b = stft_result[i+1]
        
        out_frame = []
        
        for k in range(N):
            mag_a = math.hypot(frame_a[k].real, frame_a[k].imag)
            mag_b = math.hypot(frame_b[k].real, frame_b[k].imag)
            interp_mag = (1.0 - alpha) * mag_a + alpha * mag_b

            phase = synth_phase[k]
            out_frame.append((interp_mag * complex(math.cos(phase), math.sin(phase))))

            synth_phase[k] += shift_results[i][k]

        output_segments.append(out_frame)
        m += 1

    return np.array(output_segments, dtype=complex)


    


def custom_interpolate(signal, pitch_factor):
    out_len = int(len(signal) / pitch_factor)
    resampled = [0.0] * out_len

    for n in range(out_len):
        pos = n * pitch_factor
        idx = int(pos)
        frac = pos - idx

        if idx + 1 < len(signal):
            resampled[n] = (1.0 - frac) * signal[idx] + frac * signal[idx + 1]
        elif idx < len(signal):
            resampled[n] = signal[idx]

    return resampled


def pitch_shift(signal, N, H, pitch_factor):
    original_len = len(signal)
    rate = 1.0 / pitch_factor

    frames = stft(signal, N, H)
    shifts = phase_unwrapping(frames, N, H)
    stretched_frames = accumulate_interpolate(shifts, frames, N, rate)
    stretched_signal = istft(stretched_frames, N, H)

    shifted = custom_interpolate(stretched_signal, pitch_factor)

    if len(shifted) < original_len:
        shifted.extend([0.0] * (original_len - len(shifted)))
    return shifted[:original_len]
    
    

#The following parts were written WITH the use of outside help


def load_wav(path):
    with wave.open(path, "rb") as wf:
        sample_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise ValueError("Only 16-bit PCM WAV files are supported.")

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float64)
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)
    return samples / 32768.0, sample_rate
    


def save_wav(path, samples, sample_rate):
    clipped = np.clip(np.array(samples, dtype=np.float64), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
        

if __name__ == "__main__":
    input_path = sys.argv[1] if len(sys.argv) > 1 else "input.wav"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "output.wav"
    pitch_factor = float(sys.argv[3]) if len(sys.argv) > 3 else 1.5

    print(f"Loading '{input_path}'...")
    signal, fs = load_wav(input_path)

    print(f"Shifting pitch by factor {pitch_factor} (preserving duration)...")
    shifted_signal = pitch_shift(signal, N, H, pitch_factor)

    save_wav(output_path, shifted_signal, fs)
    print(f"Saved '{output_path}' ({len(shifted_signal)} samples, {len(shifted_signal) / fs:.2f}s).")
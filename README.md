# Voice Changer (Phase Vocoder) — DSP Project (Milestone 1)

An offline Phase Vocoder implementation in Python that shifts the pitch of a 16-bit PCM WAV recording by a multiplicative factor (e.g., `1.5` shifts a ~120 Hz voice to ~180 Hz) while preserving the input audio's original duration.

## How to Run

### Option 1: Standalone Windows Executable (No Python Required)
1. Place `phase_vocoder.exe` and the sample `input.wav` file in the same folder.
2. **One-click run:** Double-click `phase_vocoder.exe`. It automatically reads `input.wav`, applies the default pitch factor of `1.5`, and saves the result as `output.wav`.
3. **Custom arguments (Command Prompt / PowerShell):**
   ```bash
   phase_vocoder.exe input.wav output.wav 1.5
   ```
   Arguments: <input_wav> <output_wav> <pitch_factor>
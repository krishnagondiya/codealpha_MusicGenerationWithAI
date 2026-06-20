import streamlit as st
import numpy as np
import scipy.io.wavfile as wavfile
import io
import music21 as m21
import random

st.set_page_config(page_title="MelodyAI", page_icon="🎵", layout="wide")

# 1. Built-in Seeds
SEEDS = {
    "Classical (Bach-like)": ["C4", "E4", "G4", "C5", "E5", "G4", "E4", "C4", "D4", "F4", "A4", "D5", "F5", "A4", "F4", "D4"],
    "Jazz (Miles-like)": ["C4", "Eb4", "G4", "Bb4", "D5", "C5", "Bb4", "G4", "Eb4", "C4", "F4", "Ab4", "C5", "Eb5", "G5"],
    "Ambient (Eno-like)": ["C4", "G4", "D5", "A5", "E6", "B5", "F#5", "C#5", "G#4", "D#4", "A#3", "F3"]
}

# 2. Simulated LSTM via Markov + Softmax Temperature
class SimulatedLSTM:
    def __init__(self, seed_sequence):
        self.vocabulary = list(set(seed_sequence))
        self.vocab_size = len(self.vocabulary)
        self.note_to_idx = {n: i for i, n in enumerate(self.vocabulary)}
        self.idx_to_note = {i: n for i, n in enumerate(self.vocabulary)}
        
        # Build transition matrix
        self.transition_matrix = np.ones((self.vocab_size, self.vocab_size)) * 0.1 # Base probability
        for i in range(len(seed_sequence) - 1):
            curr_idx = self.note_to_idx[seed_sequence[i]]
            next_idx = self.note_to_idx[seed_sequence[i+1]]
            self.transition_matrix[curr_idx, next_idx] += 1.0
            
    def generate(self, start_note, length, temperature):
        if start_note not in self.vocabulary:
            start_note = random.choice(self.vocabulary)
            
        generated = [start_note]
        curr_note = start_note
        
        for _ in range(length - 1):
            curr_idx = self.note_to_idx[curr_note]
            logits = self.transition_matrix[curr_idx]
            
            # Apply temperature scaling
            if temperature == 0:
                next_idx = np.argmax(logits)
            else:
                logits = np.log(logits + 1e-9) / temperature
                exp_logits = np.exp(logits - np.max(logits))
                probs = exp_logits / np.sum(exp_logits)
                next_idx = np.random.choice(self.vocab_size, p=probs)
                
            next_note = self.idx_to_note[next_idx]
            generated.append(next_note)
            curr_note = next_note
            
        return generated

# 3. Audio Synthesis
def synthesize_audio(note_sequence, tempo=120):
    sample_rate = 44100
    beat_duration = 60.0 / tempo
    audio_data = []
    
    for note_name in note_sequence:
        # Convert note name to frequency
        n = m21.pitch.Pitch(note_name)
        freq = n.frequency
        
        # Generate sine wave for this note
        t = np.linspace(0, beat_duration, int(sample_rate * beat_duration), endpoint=False)
        # Envelope to avoid clicks (ADSR simplified)
        envelope = np.ones_like(t)
        attack_time = int(0.05 * sample_rate)
        decay_time = int(0.05 * sample_rate)
        if len(t) > attack_time + decay_time:
            envelope[:attack_time] = np.linspace(0, 1, attack_time)
            envelope[-decay_time:] = np.linspace(1, 0, decay_time)
            
        wave = 0.5 * np.sin(2 * np.pi * freq * t) * envelope
        audio_data.append(wave)
        
    audio_array = np.concatenate(audio_data)
    # Normalize to 16-bit PCM
    audio_array = np.int16(audio_array / np.max(np.abs(audio_array)) * 32767)
    
    # Save to BytesIO
    wav_io = io.BytesIO()
    wavfile.write(wav_io, sample_rate, audio_array)
    wav_io.seek(0)
    return wav_io

# 4. MIDI Generation
def create_midi(note_sequence):
    stream = m21.stream.Stream()
    for note_name in note_sequence:
        n = m21.note.Note(note_name)
        n.quarterLength = 1.0
        stream.append(n)
        
    mf = m21.midi.translate.streamToMidiFile(stream)
    
    class FakeFile:
        def __init__(self):
            self.data = bytearray()
        def write(self, b):
            self.data.extend(b)
        def close(self):
            pass
            
    ff = FakeFile()
    mf.openFileLike(ff)
    mf.writestr()
    
    midi_io = io.BytesIO(ff.data)
    return midi_io

# 5. UI
st.title("🎵 MelodyAI")
st.markdown("### Deep Learning Music Generation")

st.sidebar.header("Configuration")
genre = st.sidebar.selectbox("Seed Genre", list(SEEDS.keys()))
seq_length = st.sidebar.slider("Sequence Length", min_value=10, max_value=100, value=30, step=1)
temperature = st.sidebar.slider("Temperature (Creativity)", min_value=0.1, max_value=2.0, value=1.0, step=0.1)

if st.button("Generate Music Sequence", type="primary"):
    with st.spinner("Initializing Simulated LSTM Model..."):
        seed_data = SEEDS[genre]
        model = SimulatedLSTM(seed_data)
        
    with st.spinner("Generating sequence..."):
        start_note = seed_data[0]
        generated_notes = model.generate(start_note, seq_length, temperature)
        
    with st.spinner("Synthesizing Audio..."):
        wav_io = synthesize_audio(generated_notes)
        
    with st.spinner("Creating MIDI file..."):
        midi_io = create_midi(generated_notes)
        
    st.success("Music generated successfully!")
    
    # Display visualizer (simple piano roll proxy using heights for pitches)
    st.subheader("Generated Sequence Visualizer")
    pitch_heights = [m21.pitch.Pitch(n).midi for n in generated_notes]
    st.bar_chart(pitch_heights)
    
    st.markdown("### 🎧 Listen")
    st.audio(wav_io, format="audio/wav")
    
    st.markdown("### 💾 Download")
    st.download_button(
        label="Download MIDI File",
        data=midi_io,
        file_name="melody.mid",
        mime="audio/midi"
    )

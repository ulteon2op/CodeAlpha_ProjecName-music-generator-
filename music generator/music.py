import glob
import numpy as np
from music21 import converter, instrument, note, chord, stream
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# ---------- Load MIDI Files ----------
notes = []

for file in glob.glob("dataset/*.mid"):
    print("Reading:", file)
    midi = converter.parse(file)

    parts = instrument.partitionByInstrument(midi)

    if parts:
        notes_to_parse = parts.parts[0].recurse()
    else:
        notes_to_parse = midi.flat.notes

    for element in notes_to_parse:
        if isinstance(element, note.Note):
            notes.append(str(element.pitch))
        elif isinstance(element, chord.Chord):
            notes.append(".".join(str(n) for n in element.normalOrder))

print("Total Notes:", len(notes))

# ---------- Prepare Dataset ----------
sequence_length = 100

pitchnames = sorted(set(notes))

note_to_int = {n: i for i, n in enumerate(pitchnames)}
int_to_note = {i: n for i, n in enumerate(pitchnames)}

network_input = []
network_output = []

for i in range(len(notes) - sequence_length):
    input_seq = notes[i:i + sequence_length]
    output_note = notes[i + sequence_length]

    network_input.append([note_to_int[n] for n in input_seq])
    network_output.append(note_to_int[output_note])

network_input = np.reshape(
    network_input,
    (len(network_input), sequence_length, 1)
)

network_input = network_input / float(len(pitchnames))
network_output = to_categorical(network_output)

# ---------- Build LSTM Model ----------
model = Sequential()

model.add(LSTM(
    512,
    input_shape=(network_input.shape[1], network_input.shape[2]),
    return_sequences=True
))

model.add(Dropout(0.3))

model.add(LSTM(512))

model.add(Dense(256, activation="relu"))

model.add(Dropout(0.3))

model.add(Dense(len(pitchnames), activation="softmax"))

model.compile(
    loss="categorical_crossentropy",
    optimizer="adam"
)

print(model.summary())

# ---------- Train ----------
model.fit(
    network_input,
    network_output,
    epochs=50,
    batch_size=64
)

model.save("music_model.h5")

# ---------- Generate Music ----------
start = np.random.randint(0, len(network_input) - 1)

pattern = network_input[start]

prediction_output = []

for i in range(300):

    prediction_input = np.reshape(pattern, (1, len(pattern), 1))

    prediction = model.predict(prediction_input, verbose=0)

    index = np.argmax(prediction)

    result = int_to_note[index]

    prediction_output.append(result)

    pattern = np.append(pattern, index / float(len(pitchnames)))
    pattern = pattern[1:]

# ---------- Convert to MIDI ----------
offset = 0
output_notes = []

for item in prediction_output:

    if "." in item or item.isdigit():

        notes_in_chord = item.split(".")
        chord_notes = []

        for current_note in notes_in_chord:
            new_note = note.Note(int(current_note))
            new_note.storedInstrument = instrument.Piano()
            chord_notes.append(new_note)

        new_chord = chord.Chord(chord_notes)
        new_chord.offset = offset
        output_notes.append(new_chord)

    else:

        new_note = note.Note(item)
        new_note.offset = offset
        new_note.storedInstrument = instrument.Piano()
        output_notes.append(new_note)

    offset += 0.5

midi_stream = stream.Stream(output_notes)

midi_stream.write("midi", fp="generated_music.mid")

print("\nMusic generation completed successfully!")
print("Generated file: generated_music.mid")
let reconnectTimer = null;
let retryCount = 0;
let socket  = null;
const MAX_RETRY_DELAY = 1000; // Cap the delay at 10 seconds

const ASR_LANGUAGE_TOKEN = 11528 // This is the 'language' token, after which starts the language name
const ASR_START_TOKEN = 151704 // This is the start token.

const SKIP_TOKENS = [ /*INSERT_SKIP_TOKENS*/ ];

let reference_asr = null;

async function getAudioSamples(url) {
  try {
    // 1. Fetch the MP3 file from the URL
    const response = await fetch(url);
    const arrayBuffer = await response.arrayBuffer();

    // 2. Initialize the AudioContext
    // const audioContext = new (window.AudioContext || window.webkitAudioContext)();
    // Force the AudioContext to initialize at exactly 16000 Hz
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    const audioContext = new AudioContextClass({ sampleRate: 16000 });


    // 3. Decode the compressed MP3 data into a PCM AudioBuffer
    const audioBuffer = await audioContext.decodeAudioData(arrayBuffer);

    // 4. Extract metadata and channel data
    const sampleRate = audioBuffer.sampleRate;    // e.g., 44100
    const duration = audioBuffer.duration;        // Total duration in seconds
    const numberOfChannels = audioBuffer.numberOfChannels; // 1 for mono, 2 for stereo

    console.log(`Successfully decoded! Sample Rate: ${sampleRate}Hz, Duration: ${duration}s`);

    // 5. Get the raw float samples for each channel
    const channelsData = [];
    for (let channel = 0; channel < numberOfChannels; channel++) {
      // Each channel returns a Float32Array where values range from -1.0 to 1.0
      channelsData.push(audioBuffer.getChannelData(channel));
    }

    // Optional: Clean up the audio context if you aren't playing audio
    await audioContext.close();

    return {
      sampleRate,
      duration,
      channelsData // Array of Float32Arrays containing the raw samples
    };

  } catch (error) {
    console.error("Error decoding audio data:", error);
    throw error;
  }
}


async function sendReferenceAudio() {
    let audio = document.getElementById("reference_audio");
    if (audio === undefined) {
        return;
    }
    let src = audio.getAttribute("src");
    getAudioSamples(src).then(audio => {
        socket.send(audio.channelsData[0]);
    });
}

async function handle_asr_response(resp) {
    console.log("response", resp)
    if (reference_asr == null) {
        reference_asr = resp;
        return;
    }

    let scored_asr = document.getElementById("scored_asr");

    const table = document.createElement('table');
    const tbody = document.createElement('tbody');

    const reference_row = document.createElement('tr');
    const our_row = document.createElement('tr');

    let min_of_both = Math.min(resp.segments.length - 1, reference_asr.segments.length - 1);
    let added_entries = 0;
    for (let i = 3; i < min_of_both; i++){
        let reference_segment = reference_asr.segments[i];


        let our_segment = resp.segments[i];
        console.log("i", i, "ref", reference_segment, " our", our_segment);
        const ref_scored_token = reference_segment.alternatives[0];
        if (SKIP_TOKENS.includes(ref_scored_token.token)) {
            continue;
        }
        const ref_cell = document.createElement('th');
        ref_cell.textContent = `${ref_scored_token.text} ${ref_scored_token.score.toFixed(1)}`;
        reference_row.append(ref_cell)

        // First, search from the start.
        let found_a_hit = false;
        for (let a = 0; a < our_segment.alternatives.length; a++){
            let our_scored_token = our_segment.alternatives[a];
            if (ref_scored_token.token == our_scored_token.token) {
                console.log("found hit on a", a, our_scored_token);

                const our_cell = document.createElement('td');
                const our_cell_text = document.createElement('span');
                let round_score_ratio = Math.round((our_scored_token.score / ref_scored_token.score) * 100.0);
                our_cell_text.textContent = `${our_scored_token.text} #${a}  ${our_scored_token.score.toFixed(1)} (${round_score_ratio}%)`;
                our_cell.append(our_cell_text);
                if (a == 0) {
                    our_cell_text.classList.add('score_success');
                }
                our_row.append(our_cell);
                added_entries++;
                found_a_hit = true;
                break;
            }
        }
        if (found_a_hit == false) {
            const our_cell = document.createElement('td');
            our_cell.textContent = "😭";
            our_row.append(our_cell);
            added_entries++;
        }

        // If we didn't find a hit from the start... we should search anywhere in the string, it could be that
        // we're practicing a single word.
    }

    // Ensure same number of elements.
    for (let extra = added_entries; extra < (reference_asr.segments.length -2 -3 ); extra++){
        const our_cell = document.createElement('td');
        our_cell.innerHTML = "&nbsp;";
        our_row.append(our_cell);
    }

    tbody.appendChild(our_row);
    tbody.appendChild(reference_row);

    table.appendChild(tbody);

    scored_asr.prepend(table);
}

// index.html
async function openSocket() {
    if (reconnectTimer) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
    }
    // 1. Connect to the WebSocket server
    //const socket = new WebSocket('ws://localhost:8080');
    const wsProtocol =
        location.protocol === "https:" ? "wss://" : "ws://";
    const wsUrl = wsProtocol + location.host + "/ws";
    socket = new WebSocket(wsUrl);

    socket.onopen = async () => {
        console.log(
            "Connected to server, starting audio capture...",
        );
        console.log("Dispatching reference audio");
        sendReferenceAudio();
    };

    socket.onclose = () => {
        console.log("WebSocket closed.");
        socket = null;

        // 2. Calculate exponential backoff delay (e.g., 1s, 2s, 4s, 8s...)
        const delay = Math.min(
            100 * Math.pow(2, retryCount),
            MAX_RETRY_DELAY,
        );
        retryCount++;

        console.log(
            `Attempting reconnection in ${delay / 1000} seconds...`,
        );

        // 3. Start the timer to try again
        reconnectTimer = setTimeout(() => {
            openSocket();
        }, delay);
    };

    socket.onmessage = (m) => {
        handle_asr_response(JSON.parse(m.data));

        return;
        const container = document.getElementById('rawlog');

        // 2. Create the <pre> element
        const preBlock = document.createElement('pre');

        // 3. Set the text content
        preBlock.textContent = m.data;

        // 4. Add the <pre> block to the container
        container.appendChild(preBlock);

    };
}

openSocket();

async function float32ToBase64(float32Array) {
    // 1. Create a Uint8Array view over the Float32Array's exact byte memory area
    const bytes = new Uint8Array(
        float32Array.buffer,
        float32Array.byteOffset,
        float32Array.byteLength
    );

    // 2. Wrap it into a Blob
    const blob = new Blob([bytes], { type: 'application/octet-stream' });

    // 3. Use FileReader to generate a Data URL
    return new Promise((resolve) => {
        const reader = new FileReader();
        reader.onloadend = () => {
            // Extract the pure base64 string from the data URL schema
            const base64 = reader.result.split(',')[1];
            resolve(base64);
        };
        reader.readAsDataURL(blob);
    });
}



// Usage Example:
// const mp3Url = 'https://example.com';
// getAudioSamples(mp3Url).then(audio => {
//   const leftChannel = audio.channelsData[0];
//   console.log("Total samples in Left Channel:", leftChannel.length);
//   console.log("First 5 audio samples:", leftChannel.slice(0, 5));
// });
//


async function registerReferenceButton() {
    let button = document.getElementById("uploadReference");
    if (button === undefined) {
        return;
    }
    button.addEventListener("click", (e) => {
        sendReferenceAudio();
    })
}
registerReferenceButton();

async function initVAD() {
    try {
        // Initialize the VAD instance utilizing the microphone
        const myvad = await vad.MicVAD.new({
            onSpeechStart: () => {
                let speech_el = document.getElementById("speech-state");
                if (speech_el !== null){
                    speech_el.innerText = "🎙️ Speaking detected!";
                }
                console.log("Speech started");
            },
            onSpeechEnd: (audio) => {
                let speech_el = document.getElementById("speech-state");
                if (speech_el !== null){
                    speech_el.innerText =  "🤫 Silence...";
                }
                //console.log("Speech ended. Audio data chunk size:", audio.length, "rate", audio);
                // 'audio' contains a Float32Array of the spoken segment
                // let payloadblob = float32ToBase64(audio);
                // WTH is the bitrate?!?
                const byteArray = new Uint8Array(
                    audio.buffer,
                    audio.byteOffset,
                    audio.byteLength
                );

                if (socket !== null) {
                    socket.send(byteArray);
                }
            }
        });

        // Start listening to the stream
        await myvad.start();
        let status_el = document.getElementById("status");
        if (status_el !== null){
            status_el.innerText = "VAD Ready and Listening!";
        }
    } catch (err) {
        let status_el = document.getElementById("status");
        if (status_el !== null){
            status_el.innerText = "Error: " + err.message;
        }
        console.error(err);
    }
}

// Trigger after the window loads
window.addEventListener("load", initVAD);

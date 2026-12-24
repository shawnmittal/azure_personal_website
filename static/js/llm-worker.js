// Runs a small language model entirely in the visitor's browser.
// Questions never leave the device; only the library and model weights are downloaded.
import {
    pipeline,
    TextStreamer,
    InterruptableStoppingCriteria,
} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';

const MODEL_ID = 'onnx-community/LFM2.5-350M-ONNX';
const MODEL_REVISION = '7dd4999565b0342c381ba90a3d8fc467d6df19c4';

// Everything the model knows about Shawn. Keep in sync with templates/index.html.
const SYSTEM_PROMPT = `You are the assistant on Shawn Mittal's personal website. Answer questions about Shawn in one to three short sentences, using only the facts below. If the facts do not contain the answer, say you don't know and suggest /contact.

Facts about Shawn Mittal:
- Current job: Staff AI Software Engineer at Google since 2024, developing applied AI/ML solutions for Google customers.
- Lives in Fairfax, Virginia.
- Skills: production AI/ML applications, distributed data systems, MLOps tooling.
- 2021 to 2024: AI/ML Architect at Microsoft, working with Microsoft Federal.
- 2018 to 2021: Data Science Technical Lead at Booz Allen Hamilton.
- 2017 to 2018: Operations Research Analyst (civilian) at the U.S. Air Force headquarters, on space and cybersecurity.
- 2015 to 2017: Systems Engineer (civilian) at NSWCCD, U.S. Navy, modeling ships and submarines in C# and Python.
- Education: Virginia Tech, B.S. and M.S. in Mechanical Engineering.
- Project fieldkit: an offline local LLM bundle with a terminal assistant and Wikipedia in one folder.
- Project dib-watch: county-level supply-chain risk alerts for the defense industrial base.
- Project diarization: multi-user speaker diarization, transcription and translation with open-weight models.
- Personal: dad and husband, ultralight backpacker, competes in IDPA and USPSA shooting matches.
- Contact: shawn@shawnmittal.com, github.com/shawnmittal, linkedin.com/in/shawnmittal`;

const stopper = new InterruptableStoppingCriteria();
let generator = null;

async function load() {
    // The 4-bit weights only run on WebGPU, so check before downloading anything.
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) {
        self.postMessage({ type: 'unsupported' });
        return;
    }
    generator = await pipeline('text-generation', MODEL_ID, {
        revision: MODEL_REVISION,
        dtype: 'q4',
        device: 'webgpu',
        progress_callback: (p) => {
            if (p.status === 'progress' && p.file.endsWith('.onnx_data')) {
                self.postMessage({ type: 'progress', loaded: p.loaded, total: p.total });
            }
        },
    });
    self.postMessage({ type: 'ready' });
}

async function ask(question) {
    stopper.reset();
    const streamer = new TextStreamer(generator.tokenizer, {
        skip_prompt: true,
        skip_special_tokens: true,
        callback_function: (text) => self.postMessage({ type: 'token', text }),
    });
    await generator(
        [
            { role: 'system', content: SYSTEM_PROMPT },
            { role: 'user', content: question },
        ],
        {
            max_new_tokens: 120,
            do_sample: false,
            repetition_penalty: 1.05,
            streamer,
            stopping_criteria: stopper,
        }
    );
}

self.addEventListener('message', async ({ data }) => {
    try {
        if (data.type === 'load') {
            await load();
        } else if (data.type === 'ask') {
            await ask(data.question);
            self.postMessage({ type: 'done' });
        } else if (data.type === 'stop') {
            stopper.interrupt();
        }
    } catch (err) {
        console.error(err);
        self.postMessage({ type: 'error' });
    }
});

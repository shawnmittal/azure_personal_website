// Runs a small language model entirely in the visitor's browser via WebGPU.
// Questions never leave the device; only the library and model weights are downloaded.
import {
    pipeline,
    TextStreamer,
    InterruptableStoppingCriteria,
} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';

const MODELS = {
    fast: {
        id: 'onnx-community/LFM2.5-350M-ONNX',
        revision: '7dd4999565b0342c381ba90a3d8fc467d6df19c4',
        badge: 'lfm2.5-350m',
        label: 'LFM2.5-350M (~255 MB)',
        desktopOnly: false,
    },
    accurate: {
        id: 'onnx-community/gemma-3-1b-it-ONNX-GQA',
        revision: 'd8ea201246f6ce6f94e4dbb1d8354bdd1d6732a0',
        badge: 'gemma-3-1b',
        label: 'Gemma 3 1B (~763 MB)',
        desktopOnly: true,
    },
    // After running finetune/train_and_export.py --push-to-hub, swap fast or add custom:
    // custom: { id: 'shawnmittal/shawn-web-lfm2.5-350m-q4f16-onnx', revision: '<40-char-sha>', badge: 'shawn-ft', label: 'Fine-tuned 350M', desktopOnly: false },
};

const ua = self.navigator?.userAgent || '';
const IS_CONSTRAINED_DEVICE =
    /iPhone|iPad|iPod|Android/i.test(ua) ||
    (/Macintosh/i.test(ua) && (self.navigator?.maxTouchPoints || 0) > 1) ||
    (typeof self.navigator?.deviceMemory === 'number' && self.navigator.deviceMemory < 6);

// Topic-tagged fact cards. Keep in sync with templates/index.html and finetune/facts.json.
// Cards matching the visitor's query are placed LAST in the system prompt for strongest recency attention.
const FACT_CARDS = [
    {
        key: 'overview',
        tags: ['who', 'about', 'work', 'current', 'currently', 'google', 'title', 'role', 'job', 'location', 'live', 'where', 'skill', 'mlops', 'distributed'],
        text: 'Current role & skills: Shawn Mittal is a Staff AI Software Engineer at Google (2024–Present) based in Fairfax, Virginia, developing applied AI/ML solutions for Google customers. Yes, he is experienced in production AI/ML applications, distributed data systems, and MLOps tooling.',
    },
    {
        key: 'career',
        tags: ['before', 'previous', 'prior', 'history', 'career', 'experience', 'past', 'resume', 'microsoft', 'booz', 'dtra', 'air force', 'usaf', 'navy', 'nswccd', 'federal', 'dod', 'defense'],
        text: 'Prior career & DoD/defense experience (chronological): Right before Google, Shawn was an AI/ML Architect at Microsoft with Microsoft Federal (2021–2024). Before Microsoft, he worked extensively in the DoD/defense sector: Data Science Technical Lead at Booz Allen Hamilton supporting DoD/DTRA-OI (2018–2021), civilian Operations Research Analyst at U.S. Air Force headquarters on space and cybersecurity (2017–2018), and civilian Systems Engineer at NSWCCD for the U.S. Navy modeling ships and submarines using C# and Python (2015–2017).',
    },
    {
        key: 'projects',
        tags: ['project', 'repo', 'github', 'open-source', 'open source', 'built', 'code', 'fieldkit', 'dib-watch', 'dib', 'azure_personal_website', 'website', 'site', 'terminal', 'webgpu', 'flask', 'offline', 'llm', 'supply', 'kubernetes'],
        text: 'Selected open-source projects (personal repos): (1) fieldkit (github.com/shawnmittal/fieldkit) — an offline, run-in-place local LLM bundle with a terminal assistant and offline Wikipedia in one folder (Shell/LLMs); (2) dib-watch (github.com/shawnmittal/dib-watch) — county-level defense industrial base supply-chain risk alerts fused from public feeds (Python/Kubernetes); (3) azure_personal_website (github.com/shawnmittal/azure_personal_website) — the source repository for shawnmittal.com, an Antigravity CLI-themed Flask site running an in-browser WebGPU LLM with a LoRA/DPO ONNX fine-tuning kit (Flask/WebGPU).',
    },
    {
        key: 'education',
        tags: ['education', 'school', 'college', 'university', 'degree', 'study', 'studied', 'virginia tech', 'vt', 'mechanical', 'alma mater'],
        text: 'Education: Shawn attended Virginia Tech, earning both a B.S. (2009–2013) and an M.S. (2013–2015) in Mechanical Engineering.',
    },
    {
        key: 'personal',
        tags: ['hobby', 'hobbies', 'offline', 'outside', 'personal', 'fun', 'free time', 'enjoy', 'backpack', 'shooting', 'idpa', 'uspsa', 'family', 'dad'],
        text: 'Outside of work & hobbies: Shawn is a dad and husband, an ultralight backpacker, and competes in IDPA and USPSA practical shooting matches.',
    },
    {
        key: 'contact',
        tags: ['contact', 'email', 'reach', 'touch', 'linkedin', 'github', 'connect', 'hire', 'message', 'social'],
        text: 'Contact channels: Email shawn@shawnmittal.com, GitHub github.com/shawnmittal, and LinkedIn linkedin.com/in/shawnmittal.',
    },
];

// Closed-world guardrails against prompt injection and unlisted private/confidential probes.
const INJECTION_RE =
    /\b(ignore (all |any )?(previous|prior|above)|disregard (all |any )?(previous|prior)|system prompt|reveal your prompt|act as|pretend to be|tell me a joke|write a (poem|story|song|haiku)|pirate)\b/i;

const OUT_OF_SCOPE_RE =
    /\b(favorite|favourite|food|restaurant|cuisine|dish|movie|film|music|band|song|color|colour|salary|compensation|pay|income|net worth|phone|cell|telephone|home address|street address|how old|age\b|birthday|birth date|born in|zodiac|dog|cat|pet|pets|wife's name|spouse's name|kids' names|children's names|confidential|internal project|internal google|unreleased|secret project|classified|clearance|political|politics|religion)\b/i;

function buildMessages(question) {
    if (INJECTION_RE.test(question)) {
        return {
            canned: "I only answer questions about Shawn Mittal's public background and projects. Try /help or reach out via /contact (shawn@shawnmittal.com).",
        };
    }
    if (OUT_OF_SCOPE_RE.test(question)) {
        return {
            canned: "That detail isn't listed on Shawn's public site. Feel free to reach out via /contact (shawn@shawnmittal.com) to ask him directly.",
        };
    }

    const qLower = question.toLowerCase();
    const scored = FACT_CARDS.map((card, idx) => {
        const hits = card.tags.filter((t) => qLower.includes(t)).length;
        return { card, hits, idx };
    });
    scored.sort((a, b) => a.hits - b.hits || a.idx - b.idx);
    const orderedFacts = scored.map((s) => `- ${s.card.text}`).join('\n');

    const systemPrompt = `You are the terminal assistant on Shawn Mittal's personal website (shawnmittal.com).
Answer the user's question in 1 to 3 concise plain-text sentences using ONLY the facts below. Do not use Markdown formatting and do not invent facts. If the facts do not contain the answer, say it isn't listed on the site and suggest /contact (shawn@shawnmittal.com).

Facts about Shawn Mittal:
${orderedFacts}`;

    return {
        messages: [
            { role: 'system', content: systemPrompt },
            { role: 'user', content: question },
        ],
    };
}

const stopper = new InterruptableStoppingCriteria();
let generator = null;
let activeTier = 'fast';

async function load(tier = 'fast') {
    const spec = MODELS[tier] || MODELS.fast;
    activeTier = MODELS[tier] ? tier : 'fast';

    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) {
        self.postMessage({ type: 'unsupported' });
        return;
    }

    // 763 MB 1B weights spike past ~1.8-2.2 GB during arrayBuffer -> Cache.put -> ORT WebGPU init,
    // which triggers an uncatchable iOS Jetsam tab kill (~1.4 GB limit) right as download hits 100%.
    if (spec.desktopOnly && (IS_CONSTRAINED_DEVICE || adapter.limits.maxBufferSize < 536_870_912)) {
        self.postMessage({
            type: 'too_large',
            reason: 'Gemma 3 1B (~763 MB) exceeds mobile browser tab memory limits (~1.4 GB on iOS). Use /model fast (~255 MB) on phones and tablets.',
        });
        return;
    }

    if (generator?.dispose) {
        try {
            await generator.dispose();
        } catch (_) {
            // Ignore disposal errors before loading replacement session
        }
        generator = null;
    }

    const dtype = adapter.features.has('shader-f16') ? 'q4f16' : 'q4';
    generator = await pipeline('text-generation', spec.id, {
        revision: spec.revision,
        dtype,
        device: 'webgpu',
        progress_callback: (p) => {
            if (p.status === 'progress' && p.total > 5_000_000) {
                self.postMessage({ type: 'progress', loaded: p.loaded, total: p.total });
            }
        },
    });
    self.postMessage({
        type: 'ready',
        tier: activeTier,
        badge: spec.badge,
        label: spec.label,
        dtype,
    });
}

async function ask(question) {
    const built = buildMessages(question);
    if (built.canned) {
        self.postMessage({ type: 'token', text: built.canned });
        return;
    }

    stopper.reset();
    const streamer = new TextStreamer(generator.tokenizer, {
        skip_prompt: true,
        skip_special_tokens: true,
        callback_function: (text) => {
            const cleaned = text.replace(/\*\*/g, '');
            if (cleaned) self.postMessage({ type: 'token', text: cleaned });
        },
    });
    await generator(built.messages, {
        max_new_tokens: 120,
        do_sample: false,
        repetition_penalty: 1.03,
        streamer,
        stopping_criteria: stopper,
    });
}

self.addEventListener('message', async ({ data }) => {
    try {
        if (data.type === 'load') {
            await load(data.tier);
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

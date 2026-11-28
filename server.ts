import 'dotenv/config';
import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';
import { solveCircuit } from './src/physics/circuit.ts';
import type {
  CircuitConfig,
  DiagnosticResponse,
  FollowUpMessage,
  StudentPrediction,
  SupportedLanguage,
} from './src/types/lab.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const ACTIVE_GEMINI_MODEL = 'gemini-4-hydrogen';

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error(
      'GEMINI_API_KEY is not configured. Please add your API key in Settings > Secrets.'
    );
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

const VALID_LANGUAGES = new Set<SupportedLanguage>([
  'English',
  'Kannada',
  'Hindi',
  'Tamil',
  'Telugu',
  'Marathi',
]);

const LANGUAGE_GUIDANCE: Record<SupportedLanguage, string> = {
  English:
    'Write socraticHint, physicalAnalogyTitle, physicalAnalogy, and guidingQuestion in clear, encouraging English suitable for high-school STEM students.',
  Kannada:
    'Write socraticHint, physicalAnalogyTitle, physicalAnalogy, and guidingQuestion strictly in natural, idiomatic Kannada script (ಕನ್ನಡ), using everyday Karnataka/Indian physical analogies (e.g., overhead water tank & pipes, Bengaluru traffic lanes, BESCOM household parallel wiring). Keep technical symbols like V, A, Ω, R1, R2 clear.',
  Hindi:
    'Write socraticHint, physicalAnalogyTitle, physicalAnalogy, and guidingQuestion strictly in natural, idiomatic Hindi Devanagari script (हिन्दी), using everyday Indian physical analogies (e.g., overhead water tank & pipes, toll plaza lanes, household parallel wiring). Keep symbols like V, A, Ω, R1, R2 clear.',
  Tamil:
    'Write socraticHint, physicalAnalogyTitle, physicalAnalogy, and guidingQuestion strictly in natural, idiomatic Tamil script (தமிழ்), using everyday Tamil Nadu/Indian physical analogies (e.g., Mettur canal/water pipes, highway toll lanes, household parallel wiring). Keep symbols like V, A, Ω, R1, R2 clear.',
  Telugu:
    'Write socraticHint, physicalAnalogyTitle, physicalAnalogy, and guidingQuestion strictly in natural, idiomatic Telugu script (తెలుగు), using everyday physical analogies (e.g., water tank & irrigation channels, multi-lane road, household parallel wiring). Keep symbols like V, A, Ω, R1, R2 clear.',
  Marathi:
    'Write socraticHint, physicalAnalogyTitle, physicalAnalogy, and guidingQuestion strictly in natural, idiomatic Marathi Devanagari script (मराठी), using everyday Maharashtra/Indian physical analogies (e.g., water tank & taps, Mumbai suburban rail/road lanes, household parallel wiring). Keep symbols like V, A, Ω, R1, R2 clear.',
};

const app = express();
app.use(express.json({ limit: '1mb' }));

app.get('/api/health', (_req, res) => {
  res.json({ ok: true, model: ACTIVE_GEMINI_MODEL });
});

app.post('/api/diagnose', async (req, res) => {
  try {
    const body = req.body as {
      config?: CircuitConfig;
      prediction?: StudentPrediction;
      language?: SupportedLanguage;
    };

    if (!body?.config || !body?.prediction) {
      res.status(400).json({ error: 'Circuit configuration and student prediction are required.' });
      return;
    }

    const language: SupportedLanguage = VALID_LANGUAGES.has(body.language as SupportedLanguage)
      ? (body.language as SupportedLanguage)
      : 'English';

    const config: CircuitConfig = {
      topology: body.config.topology === 'parallel' ? 'parallel' : 'series',
      sourceVoltage: Number(body.config.sourceVoltage) || 12,
      r1: Math.max(0.5, Number(body.config.r1) || 4),
      r2: Math.max(0.5, Number(body.config.r2) || 8),
      switchClosed: Boolean(body.config.switchClosed),
      faultMode: body.config.faultMode === 'open_r2' ? 'open_r2' : 'none',
    };

    const prediction: StudentPrediction = {
      predictedV1: String(body.prediction.predictedV1 ?? '').trim(),
      predictedV2: String(body.prediction.predictedV2 ?? '').trim(),
      predictedITotal: String(body.prediction.predictedITotal ?? '').trim(),
      predictedI1: String(body.prediction.predictedI1 ?? '').trim(),
      predictedI2: String(body.prediction.predictedI2 ?? '').trim(),
      studentObservation: String(body.prediction.studentObservation ?? '').trim(),
    };

    const readings = solveCircuit(config);
    const ai = getGeminiClient();

    const prompt = `Analyze this STEM lab student's circuit prediction and observation.

BENCH CIRCUIT CONFIGURATION:
- Topology: ${config.topology.toUpperCase()}
- Source Voltage (Vs): ${config.sourceVoltage} V
- Resistor R1: ${config.r1} Ω
- Resistor R2: ${config.r2} Ω
- Main Switch: ${config.switchClosed ? 'CLOSED' : 'OPEN'}
- Branch R2 Fault Test: ${config.faultMode === 'open_r2' ? 'R2 DISCONNECTED / OPEN' : 'Normal (R2 connected)'}

EXACT MEASURED PHYSICS GROUND TRUTH (do NOT reveal these exact numerical answers directly to the student in socraticHint or guidingQuestion):
- Equivalent Resistance (Req): ${readings.rEq === null ? 'Open circuit (infinite)' : `${readings.rEq} Ω`}
- Voltage across R1 (V1): ${readings.v1} V
- Voltage across R2 (V2): ${readings.v2} V
- Total Current from Source (I_total): ${readings.iTotal} A
- Current through R1 (I1): ${readings.i1} A
- Current through R2 (I2): ${readings.i2} A

STUDENT PREDICTION & OBSERVATION:
- Predicted V1: ${prediction.predictedV1 || 'not entered'} V
- Predicted V2: ${prediction.predictedV2 || 'not entered'} V
- Predicted I_total: ${prediction.predictedITotal || 'not entered'} A
- Predicted I1: ${prediction.predictedI1 || 'not entered'} A
- Predicted I2: ${prediction.predictedI2 || 'not entered'} A
- Student Observation / Reasoning: "${prediction.studentObservation || 'No written reasoning provided; diagnose solely from the predicted V and I numbers.'}"

TARGET LANGUAGE: ${language}
${LANGUAGE_GUIDANCE[language]}

CRITICAL PEDAGOGICAL RULES:
1. Never give away the numerical answers (never state the exact target V1, V2, I_total, I1, or I2 values) inside socraticHint, physicalAnalogy, or guidingQuestion.
2. Compare the student's predicted ratios/relationships and written reasoning against Ohm's Law and Kirchhoff's Laws to pinpoint the exact misconception (or recognize mastery if predictions match ground truth within ~5%).
3. Give a culturally grounded physical analogy in ${language} that illuminates the specific misconception (for example, why current is conserved around a single series loop, or why parallel branches each see the full pressure/voltage difference).
4. Populate the Teacher Action Card fields in concise English so an instructor can review and approve a targeted next bench experiment.`;

    const response = await ai.models.generateContent({
      model: ACTIVE_GEMINI_MODEL,
      contents: prompt,
      config: {
        systemInstruction:
          'You are LabBridge Agent, an expert physics educator and bilingual STEM diagnostic co-pilot. You diagnose student misconceptions in DC Series and Parallel circuits, deliver Socratic hints with localized physical analogies without spoiling answers, and produce structured intervention plans for teachers.',
        thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
        responseMimeType: 'application/json',
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            misconceptionTitle: {
              type: Type.STRING,
              description: 'Concise 3-6 word diagnostic title in English.',
            },
            misconceptionCategory: {
              type: Type.STRING,
              enum: [
                'Current Consumption',
                'Voltage Distribution',
                'Branch Independence',
                'Equivalent Resistance',
                'Open Circuit Behavior',
                'Concept Mastered',
              ],
            },
            isConceptMastered: {
              type: Type.BOOLEAN,
              description: 'True only if the student predictions and reasoning are physically accurate.',
            },
            diagnosticSummary: {
              type: Type.STRING,
              description:
                '1-2 crisp sentences in English summarizing the diagnosed gap between student intuition and circuit physics.',
            },
            socraticHint: {
              type: Type.STRING,
              description: `Warm Socratic hint written strictly in ${language}, diagnosing the intuition without revealing the numerical answer.`,
            },
            physicalAnalogyTitle: {
              type: Type.STRING,
              description: `Short 3-6 word analogy title written strictly in ${language}.`,
            },
            physicalAnalogy: {
              type: Type.STRING,
              description: `2-3 sentence localized everyday physical analogy written strictly in ${language}.`,
            },
            guidingQuestion: {
              type: Type.STRING,
              description: `One targeted Socratic question written strictly in ${language} prompting the student to test on the bench.`,
            },
            englishSummaryForTeacher: {
              type: Type.STRING,
              description:
                'Concise 1-2 sentence English translation of the localized hint and analogy for instructor audit.',
            },
            teacherAction: {
              type: Type.OBJECT,
              properties: {
                priority: {
                  type: Type.STRING,
                  enum: ['High', 'Medium', 'Low'],
                },
                recommendedIntervention: {
                  type: Type.STRING,
                  description:
                    'Actionable 2-sentence lab bench intervention for the teacher to approve.',
                },
                expectedOutcome: {
                  type: Type.STRING,
                  description:
                    '1-sentence observable shift in student reasoning expected after intervention.',
                },
                suggestedBenchSetup: {
                  type: Type.OBJECT,
                  properties: {
                    topology: {
                      type: Type.STRING,
                      enum: ['series', 'parallel'],
                    },
                    sourceVoltage: { type: Type.NUMBER },
                    r1: { type: Type.NUMBER },
                    r2: { type: Type.NUMBER },
                    faultMode: {
                      type: Type.STRING,
                      enum: ['none', 'open_r2'],
                    },
                    promptForStudent: {
                      type: Type.STRING,
                      description: 'Short prompt for the student once the teacher pushes this setup.',
                    },
                  },
                  required: [
                    'topology',
                    'sourceVoltage',
                    'r1',
                    'r2',
                    'faultMode',
                    'promptForStudent',
                  ],
                },
              },
              required: [
                'priority',
                'recommendedIntervention',
                'expectedOutcome',
                'suggestedBenchSetup',
              ],
            },
          },
          required: [
            'misconceptionTitle',
            'misconceptionCategory',
            'isConceptMastered',
            'diagnosticSummary',
            'socraticHint',
            'physicalAnalogyTitle',
            'physicalAnalogy',
            'guidingQuestion',
            'englishSummaryForTeacher',
            'teacherAction',
          ],
        },
      },
    });

    const rawText = (response.text ?? '').trim();
    if (!rawText) {
      throw new Error('Model returned an empty diagnostic response.');
    }

    const parsed = JSON.parse(rawText);
    const result: DiagnosticResponse = {
      id: `diag-${Date.now()}`,
      timestamp: new Date().toISOString(),
      language,
      modelUsed: ACTIVE_GEMINI_MODEL,
      misconceptionTitle: parsed.misconceptionTitle,
      misconceptionCategory: parsed.misconceptionCategory,
      isConceptMastered: Boolean(parsed.isConceptMastered),
      diagnosticSummary: parsed.diagnosticSummary,
      socraticHint: parsed.socraticHint,
      physicalAnalogyTitle: parsed.physicalAnalogyTitle,
      physicalAnalogy: parsed.physicalAnalogy,
      guidingQuestion: parsed.guidingQuestion,
      englishSummaryForTeacher: parsed.englishSummaryForTeacher,
      teacherAction: parsed.teacherAction,
      readings,
    };

    res.json(result);
  } catch (err) {
    console.error('Error in /api/diagnose:', err);
    const message =
      err instanceof Error ? err.message : 'Failed to generate Socratic diagnosis.';
    res.status(500).json({ error: message });
  }
});

app.post('/api/socratic-followup', async (req, res) => {
  try {
    const body = req.body as {
      config?: CircuitConfig;
      language?: SupportedLanguage;
      misconceptionTitle?: string;
      history?: FollowUpMessage[];
      studentMessage?: string;
    };

    if (!body?.config || !body?.studentMessage?.trim()) {
      res.status(400).json({ error: 'Circuit context and student reply are required.' });
      return;
    }

    const language: SupportedLanguage = VALID_LANGUAGES.has(body.language as SupportedLanguage)
      ? (body.language as SupportedLanguage)
      : 'English';

    const readings = solveCircuit(body.config);
    const ai = getGeminiClient();

    const historyText = (body.history ?? [])
      .map((m) => `${m.role === 'student' ? 'Student' : 'Tutor'}: ${m.content}`)
      .join('\n');

    const prompt = `Continue the Socratic physics coaching dialogue.

CIRCUIT CONTEXT:
- Topology: ${body.config.topology.toUpperCase()}
- Vs = ${body.config.sourceVoltage} V, R1 = ${body.config.r1} Ω, R2 = ${body.config.r2} Ω
- Switch: ${body.config.switchClosed ? 'CLOSED' : 'OPEN'}, R2 Fault: ${body.config.faultMode}
- Ground Truth (DO NOT reveal numbers): V1=${readings.v1}V, V2=${readings.v2}V, Itotal=${readings.iTotal}A, I1=${readings.i1}A, I2=${readings.i2}A
- Diagnosed Concept Focus: ${body.misconceptionTitle || 'Circuit reasoning'}

CONVERSATION SO FAR:
${historyText || '(First follow-up)'}

NEW STUDENT MESSAGE:
"${body.studentMessage.trim()}"

TARGET LANGUAGE: ${language}
${LANGUAGE_GUIDANCE[language]}

Respond with a concise 2-3 sentence Socratic reply in ${language} (without giving away numerical answers) plus a short 1-sentence English gloss for the teacher.`;

    const response = await ai.models.generateContent({
      model: ACTIVE_GEMINI_MODEL,
      contents: prompt,
      config: {
        systemInstruction:
          'You are LabBridge Agent Socratic Tutor. Guide the student step-by-step in their chosen language without revealing exact numerical answers.',
        thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
        responseMimeType: 'application/json',
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            reply: {
              type: Type.STRING,
              description: `Socratic reply strictly in ${language}.`,
            },
            englishGloss: {
              type: Type.STRING,
              description: 'Concise 1-sentence English summary for the teacher.',
            },
          },
          required: ['reply', 'englishGloss'],
        },
      },
    });

    const parsed = JSON.parse((response.text ?? '{}').trim());
    res.json({
      reply: parsed.reply,
      englishGloss: parsed.englishGloss,
    });
  } catch (err) {
    console.error('Error in /api/socratic-followup:', err);
    const message = err instanceof Error ? err.message : 'Failed to continue Socratic dialogue.';
    res.status(500).json({ error: message });
  }
});

async function startServer() {
  const port = process.env.NODE_ENV === 'production' ? Number(process.env.PORT) || 3000 : 3000;

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    if (fs.existsSync(distPath)) {
      app.use(express.static(distPath));
      app.get('/{*splat}', (_req, res) => {
        res.sendFile(path.join(distPath, 'index.html'));
      });
    }
  }

  app.listen(port, '0.0.0.0', () => {
    console.log(`LabBridge Agent server running at http://localhost:${port}`);
  });
}

startServer();

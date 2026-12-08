import { readServerEnv, type ServerEnv } from '#/genius/server/env'
import { DEFAULT_STRONG, MODEL_ID } from '#/genius/ai/models'
import { getSupabaseConfig } from '#/genius/supabaseConfig'

export type { ServerEnv }
export { readServerEnv }

/** Everything the server reads from bindings. Secrets live here and nowhere in client code. */
export interface ServerConfig {
  supabaseUrl: string
  anonKey: string
  serviceRoleKey: string
  ownerEmails: string[]
  whopWebhookSecret: string
  whopApiKey: string
  billingManageUrl: string
  /** Geni's model: Google Gemini only. `model` is GEMINI_MODEL, or the default Studio model when unset. */
  ai: { apiKey: string; model: string }
  siteUrl: string
}

const clean = (v: string | undefined) => (v ?? '').trim()
/** GEMINI_MODEL when it looks like a model id, else the default Studio model. */
const modelOr = (v: string | undefined) => (MODEL_ID.test(clean(v)) ? clean(v) : DEFAULT_STRONG)

/**
 * Reads the Worker bindings NOW (call it inside a request handler, never at module load: secrets are only visible on
 * process.env once a request is running). Pass `env` to test with fixed values.
 */
export function readConfig(env: ServerEnv = readServerEnv()): ServerConfig {
  const pub = getSupabaseConfig()
  return {
    supabaseUrl: clean(env.SUPABASE_URL) || pub.url,
    anonKey: clean(env.SUPABASE_ANON_KEY) || pub.anonKey,
    serviceRoleKey: clean(env.SUPABASE_SERVICE_ROLE_KEY),
    ownerEmails: clean(env.OWNER_EMAILS).split(/[\s,;]+/).map((e) => e.toLowerCase()).filter(Boolean),
    whopWebhookSecret: clean(env.WHOP_WEBHOOK_SECRET),
    whopApiKey: clean(env.CRM_WHOP_API_KEY) || clean(env.WHOP_API_KEY),
    billingManageUrl: clean(env.BILLING_MANAGE_URL),
    ai: { apiKey: clean(env.GEMINI_API_KEY), model: modelOr(env.GEMINI_MODEL) },
    siteUrl: clean(env.SITE_URL),
  }
}

/** Names of the variables a feature still needs; empty when it is fully configured. */
export const missingForAuth = (c: ServerConfig) => [...(c.supabaseUrl ? [] : ['VITE_SUPABASE_URL']), ...(c.anonKey ? [] : ['VITE_SUPABASE_ANON_KEY'])]
export const missingForBackend = (c: ServerConfig) => [...missingForAuth(c), ...(c.serviceRoleKey ? [] : ['SUPABASE_SERVICE_ROLE_KEY'])]
/** Geni needs exactly one secret: the Gemini key (GEMINI_MODEL is optional). */
export const missingForAi = (c: ServerConfig) => (c.ai.apiKey ? [] : ['GEMINI_API_KEY'])

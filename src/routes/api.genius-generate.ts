import { createFileRoute } from '@tanstack/react-router'
import { GenerateWire } from '#/genius/ai/wire'
import { bearerToken } from '#/genius/server/auth'
import { readServerEnv } from '#/genius/server/env'
import { generateHandler } from '#/genius/server/handlers'
import { getSupabaseConfig } from '#/genius/supabaseConfig'
import { beginStudio, finishStudio } from '#/server/studioGate'

/**
 * Streaming endpoint for one model step. A new-CRM design can take a minute or more; a plain request that sends nothing
 * for that long is cut by the network ("Could not reach the server"). This route answers immediately with newline-delimited
 * JSON, sends a heartbeat line every few seconds while the model works, and ends with one `{"result": ...}` line.
 * Authentication, tenant derivation, rate limiting and size checks are unchanged: they run inside generateHandler.
 * Around it, the plan gate and the credit ledger: the user's plan must include Studio AI, credits are RESERVED before the model
 * is called, COMMITTED when the model answers, and RELEASED (never charged) on failure, cancellation or a dropped connection.
 * The model step has its own total time budget (TOTAL_BUDGET_MS in genius/ai/models.ts) with retries and continuation of long
 * answers inside it, so one request cannot run unbounded; a failure always arrives as a specific `{"result": {ok:false, ...}}` line.
 */
const enc = new TextEncoder()
const line = (o: unknown) => enc.encode(`${JSON.stringify(o)}\n`)
const HEARTBEAT_MS = 2500
/** the first heartbeat carries padding so a buffering proxy or HTTP/3 edge starts forwarding the stream at once */
const PAD = ' '.repeat(2048)

export const Route = createFileRoute('/api/genius-generate')({
  server: {
    handlers: {
      POST: async ({ request }: { request: Request }) => {
        let wire: GenerateWire
        try {
          wire = GenerateWire.parse(await request.json())
        } catch {
          return Response.json({ ok: false, code: 'bad_request', message: 'That request was not understood. Your CRM is unchanged.', retryable: false }, { status: 400 })
        }
        const token = bearerToken(request.headers.get('authorization') ?? undefined)
        // GENIUS_E2E_NO_AUTH is a local-test switch (see handlers.ts): it also skips billing, since there is no real user then
        const billed = readServerEnv().GENIUS_E2E_NO_AUTH !== 'true'
        const gate = billed ? await beginStudio(request, wire) : null
        if (gate && !gate.ok) return Response.json(gate.failure, { status: gate.failure.code === 'auth_required' ? 401 : 402 })
        let clientGone = false
        const stream = new ReadableStream<Uint8Array>({
          cancel() {
            clientGone = true
          },
          async start(controller) {
            controller.enqueue(line({ hb: 1, pad: PAD }))
            const timer = setInterval(() => {
              try {
                controller.enqueue(line({ hb: 1 }))
              } catch {
                /* the client went away */
              }
            }, HEARTBEAT_MS)
            try {
              const cfg = getSupabaseConfig()
              const result = await generateHandler({ env: readServerEnv(), supabase: { url: cfg.url, key: cfg.anonKey } }, token, wire)
              if (gate?.ok) await finishStudio(gate, clientGone ? 'cancelled' : result.ok ? 'success' : 'failed', { metadata: { operation: wire.operation, kind: wire.kind, code: result.ok ? undefined : result.code } })
              controller.enqueue(line({ result }))
            } catch (e) {
              console.error('[genius-generate] unexpected failure', e instanceof Error ? e.message : e)
              try {
                if (gate?.ok) await finishStudio(gate, 'failed')
              } catch {
                /* the credits stay reserved until they expire; the person still gets the error below */
              }
              controller.enqueue(line({ result: { ok: false, code: 'unavailable', message: 'Something went wrong on our side while the AI was working (not a problem with your request). Nothing was changed and no credits were used. Please try again.', retryable: true, preservedRequest: wire.variable.request } }))
            } finally {
              clearInterval(timer)
              try {
                controller.close()
              } catch {
                /* already closed */
              }
            }
          },
        })
        return new Response(stream, { headers: { 'content-type': 'application/x-ndjson; charset=utf-8', 'cache-control': 'no-store', 'x-accel-buffering': 'no' } })
      },
    },
  },
})

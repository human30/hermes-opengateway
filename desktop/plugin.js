// Shows the OpenGateway balance in Hermes Desktop's model list, as a small label on each
// OpenGateway model. Hermes draws the label; this file only says what it reads.
//
// The list never waits for it: the balance is read in the background, and a row looks up
// the last reading. A reading that failed, is too old, or belongs to another agent is not shown.
import { gatewayActivationEpoch, host, MODEL_MENU_ROW_AREA } from '@hermes/plugin-sdk'

const PROVIDER = 'opengateway'
const TICK_MS = 60_000
const REFRESH_MS = 5 * 60_000 // How often to read while nothing happens.
const RETRY_MS = 50_000 // After a failed read or a chat reply. The backend reuses an answer for 45 seconds.
const SHOWN_MS = 10 * 60_000 // A balance older than this no longer counts as current.

/** The connection and agent that `ctx.rest` goes to, or '' while Hermes can't tell whose chat is in focus. */
function currentRoute() {
  const { connectionId, focusedSessionOwner, gateway, profile } = host.state
  if (gateway.get() !== 'open') return ''
  const owner = focusedSessionOwner ? focusedSessionOwner.get() : { profile: profile.get() }
  if (!owner) return ''
  return JSON.stringify([owner.connectionId || connectionId?.get() || '', owner.profile, gatewayActivationEpoch()])
}

// The Kanban board's picker lists the default agent's models, whichever agent is in focus.
const onKanban = () => /^#\/kanban\b/.test(globalThis.location?.hash ?? '')

export default {
  id: 'opengateway',
  name: 'OpenGateway balance',
  description: 'Shows your OpenGateway balance in the model list',
  version: '0.6.0',

  register(ctx) {
    let route = ''
    let shown = ''
    let remove = null
    let askedAt = -Infinity
    let shownAt = -Infinity
    let spent = false // A chat reply has come in since the last read.
    let turn = 0

    const show = balance => {
      if (balance) shownAt = Date.now()
      if (balance === shown) return
      shown = balance
      if (!balance) {
        remove?.()
        remove = null
        return
      }
      // The same id takes the old label's place. Hermes looks rows up again when this changes.
      remove = ctx.register({
        area: MODEL_MENU_ROW_AREA,
        id: 'balance',
        data: { decorate: row => (row.provider === PROVIDER && !onKanban() ? { badge: balance } : null) }
      })
    }

    const read = async () => {
      const mine = ++turn
      askedAt = Date.now()
      spent = false
      let balance = ''
      try {
        const reply = await ctx.rest('/balance', { timeoutMs: 15_000 })
        if (typeof reply?.balance === 'string') balance = reply.balance
      } catch {
        // No backend, no key or no connection. All of them mean that there is no figure to show.
      }
      if (mine === turn && route === currentRoute()) show(balance)
    }

    const check = () => {
      const now = currentRoute()
      if (now !== route) {
        // Another agent's balance must not stay on screen, not even while the right one loads.
        route = now
        turn += 1
        askedAt = -Infinity
        show('')
      }
      if (shown && Date.now() - shownAt > SHOWN_MS) show('')
      if (!route || globalThis.document?.visibilityState === 'hidden') return
      if (Date.now() - askedAt >= (shown && !spent ? REFRESH_MS : RETRY_MS)) void read()
    }

    for (const name of ['connectionId', 'focusedSessionOwner', 'gateway', 'profile']) {
      const state = host.state[name]
      if (state) ctx.onDispose(state.listen(check))
    }
    ctx.onEvent('message.complete', () => {
      spent = true
    })
    ctx.setInterval(check, TICK_MS)
    ctx.addEventListener(window, 'focus', check)
    check()
  }
}

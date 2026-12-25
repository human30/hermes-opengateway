// Adds a small label to each OpenGateway model in Hermes Desktop's model list: the current price
// of a model whose price changes, and the OpenGateway balance on every other one. Hermes draws
// the label and has room for one per model; this file only says what it reads.
//
// The list never waits for it: both are read in the background, and a row looks up the last
// reading. A reading that failed, is too old, or belongs to another agent is not shown.
import { gatewayActivationEpoch, host, MODEL_MENU_ROW_AREA } from '@hermes/plugin-sdk'

const PROVIDER = 'opengateway'
const TICK_MS = 60_000
const REFRESH_MS = 5 * 60_000 // How often to read the balance while nothing happens.
const RETRY_MS = 50_000 // After a failed read or a chat reply. The backend reuses an answer for 45 seconds.
const SHOWN_MS = 10 * 60_000 // A balance or price older than this no longer counts as current.
const JUST_READ_MS = 60_000 // Opening the list again this soon does not read the prices again.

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
const isHidden = () => globalThis.document?.visibilityState === 'hidden'

export default {
  id: 'opengateway',
  name: 'OpenGateway balance and prices',
  description: 'Shows your OpenGateway balance and the current discounts in the model list',
  version: '0.7.0',

  register(ctx) {
    let route = ''
    let drawn = null // What the rows were last given, to redraw them only when it changes.

    let balance = ''
    let askedAt = -Infinity
    let shownAt = -Infinity
    let spent = false // A chat reply has come in since the last read.
    let turn = 0

    // For each model: when a price starts and ends, and how it reads. The catalog announces the
    // next change, so a label can switch on time without another read.
    let prices = new Map()
    let pricesAt = -Infinity
    let pricesTurn = 0
    let asking = false
    let stopWaiting = null

    const priceOf = model => {
      const now = Date.now()
      if (now - pricesAt >= SHOWN_MS) return ''
      return prices.get(model)?.find(({ from, until }) => from <= now && now < until)?.text ?? ''
    }

    const draw = () => {
      stopWaiting?.()
      stopWaiting = null
      const now = Date.now()
      const times = [...prices.values()].flat().flatMap(({ from, until }) => [from, until])
      const next = Math.min(...[...times, pricesAt + SHOWN_MS].filter(time => time > now))
      if (prices.size && next < Infinity) stopWaiting = ctx.setTimeout(draw, next - now)

      const labels = JSON.stringify([balance, ...[...prices.keys()].map(model => [model, priceOf(model)])])
      if (labels === drawn) return
      drawn = labels
      // The same id takes the old labels' place. Hermes looks rows up again when this changes.
      ctx.register({
        area: MODEL_MENU_ROW_AREA,
        id: 'balance',
        data: {
          decorate: row => {
            if (row.provider !== PROVIDER || onKanban()) return null
            // Hermes looks a row up when it draws it, so the list is open now.
            if (route && !asking && Date.now() - pricesAt >= JUST_READ_MS && !isHidden()) {
              asking = true
              ctx.setTimeout(readPrices, 0)
            }
            const badge = priceOf(row.model) || balance
            return badge ? { badge } : null
          }
        }
      })
    }

    const readPrices = async () => {
      const mine = ++pricesTurn
      const from = route
      const started = Date.now()
      let read = new Map()
      let age = 0
      try {
        const reply = await ctx.rest('/prices', { timeoutMs: 15_000 })
        for (const [model, phases] of Object.entries(reply?.prices ?? {})) {
          read.set(model, phases.map(([from, until, text]) => ({ from: from ?? 0, until: until ?? Infinity, text })))
        }
        age = Number(reply?.age_ms) || 0
      } catch {
        read = new Map() // No price to show, for the reasons that there can be no balance.
      }
      if (mine !== pricesTurn) return
      asking = false
      if (from !== currentRoute()) return
      prices = read
      pricesAt = started - age
      draw()
    }

    const show = amount => {
      if (amount) shownAt = Date.now()
      balance = amount
      draw()
    }

    const read = async () => {
      const mine = ++turn
      askedAt = Date.now()
      spent = false
      let amount = ''
      try {
        const reply = await ctx.rest('/balance', { timeoutMs: 15_000 })
        if (typeof reply?.balance === 'string') amount = reply.balance
      } catch {
        // No backend, no key or no connection. All of them mean that there is no figure to show.
      }
      if (mine === turn && route === currentRoute()) show(amount)
    }

    const check = () => {
      const now = currentRoute()
      if (now !== route || drawn === null) {
        // Another agent's figures must not stay on screen, not even while the right ones load.
        route = now
        turn += 1
        askedAt = -Infinity
        pricesTurn += 1
        prices = new Map()
        pricesAt = -Infinity
        asking = false
        drawn = null
        show('')
      }
      if (balance && Date.now() - shownAt > SHOWN_MS) show('')
      if (!route || isHidden()) return
      if (Date.now() - askedAt >= (balance && !spent ? REFRESH_MS : RETRY_MS)) void read()
    }

    for (const name of ['connectionId', 'focusedSessionOwner', 'gateway', 'profile']) {
      const state = host.state[name]
      if (state) ctx.onDispose(state.listen(check))
    }
    // An answer that arrives after the plugin was switched off must not bring the labels back.
    ctx.onDispose(() => {
      turn += 1
      pricesTurn += 1
    })
    ctx.onEvent('message.complete', () => {
      spent = true
    })
    ctx.setInterval(check, TICK_MS)
    ctx.addEventListener(window, 'focus', check)
    check()
  }
}

// Shows two things in Hermes Desktop's model list: the current price of each OpenGateway model, in
// the place where Hermes shows the prices of other providers, and the OpenGateway balance beside
// the provider's name.
//
// Hermes draws both from the list that its backend sent, and has no way to add to it. So this file
// fills them into the Desktop's cached copy of that list, in the OpenGateway entry only, and puts
// back what was there as soon as a figure is no longer current. Hermes itself still decides how a
// price looks, and shows none while its "Model pricing" setting is off. In a Hermes where that copy
// can't be found, the figures go into the label that plugins may add to a model's row.
import * as sdk from '@hermes/plugin-sdk'

const { gatewayActivationEpoch, host, MODEL_MENU_ROW_AREA } = sdk

const PROVIDER = 'opengateway'
const JUST_READ_MS = 60_000 // Opening the list again this soon does not read the figures again.
const SHOWN_MS = 10 * 60_000 // A figure older than this no longer counts as current.
const FILLED = Symbol.for('hermes-opengateway.filled') // On an entry that was filled in: what Hermes had there.

/** The agent and connection that `ctx.rest` goes to, or null while Hermes can't tell whose chat is in focus. */
function currentOwner() {
  const { connectionId, focusedSessionOwner, gateway, profile } = host.state
  if (gateway.get() !== 'open') return null
  const owner = focusedSessionOwner ? focusedSessionOwner.get() : { profile: profile.get() }
  return owner && { connection: owner.connectionId || connectionId?.get() || 'local', profile: owner.profile }
}

/** Whether a cached list is that agent's. Its key is ['model-options', agent, chat or 'global', 'owner', connection]. */
function isOwn([, profile, chat, , connection], owner) {
  const { activeSessionId, connectionId, focusedSessionId } = host.state
  if (chat !== 'global') return chat === (focusedSessionId ?? activeSessionId)?.get()
  return profile === owner.profile && (connection || connectionId?.get() || 'local') === owner.connection
}

/** The OpenGateway entry of a list with these figures in it, or as Hermes had it when there are none. */
function filled(entry, figures) {
  const before = entry[FILLED]
  if ((before?.figures ?? null) === figures) return entry
  const { name, aliases, pricing } = before ?? entry
  const next = { ...entry, name, aliases, pricing }
  delete next[FILLED]
  if (!figures) return next
  if (figures.balance) {
    // A search for "4.1" must not find every OpenGateway model because the balance is $14.10.
    // So its characters are kept apart by a space without a width.
    next.name = `${name} · ${[...figures.balance].join('\u200b')}`
    next.aliases = [...(aliases ?? []), name] // Hermes also knows a provider by its name.
  }
  next.pricing = pricing ?? figures.pricing
  next[FILLED] = { figures, name, aliases, pricing }
  return next
}

/** While Nous' prices load, Hermes finds the last ones by the list object, so that must stay the same one. */
const nousIsLoading = entries =>
  entries.some(({ slug, usage_multipliers, pricing_pending, free_tier_pending }) =>
    slug === 'nous' && usage_multipliers && (pricing_pending || free_tier_pending))

// The Kanban board's picker lists the default agent's models, whichever agent is in focus.
const onKanban = () => /^#\/kanban\b/.test(globalThis.location?.hash ?? '')

export default {
  id: 'opengateway',
  name: 'OpenGateway balance and prices',
  description: 'Shows your OpenGateway balance and the current model prices in the model list',
  version: '0.8.0',

  register(ctx) {
    let owner = null
    let route = ''
    let turn = 0 // Goes up when an answer that is still on its way must no longer be used.
    let askedAt = -Infinity
    let opened = false

    let balance = ''
    let balanceAt = -Infinity
    // For each model, what it costs and when. The catalog announces the next change, so a price
    // can change on time without another read.
    let prices = new Map()
    let pricesAt = -Infinity

    let figures = null // What is current: { balance, pricing }, or null when there is nothing to show.
    let drawn = '' // The same as text.
    let labels = null // What the rows' labels were made from, '' without any.
    let filling = false
    let stopWaiting = null

    /** Brings Hermes' cached lists up to date, and tells whether OpenGateway is in one. */
    const fillIn = () => {
      let found = false
      for (const query of sdk.queryClient.getQueryCache().findAll({ queryKey: ['model-options'] })) {
        const { data } = query.state
        const entry = Array.isArray(data?.providers) && data.providers.find(({ slug }) => slug === PROVIDER)
        if (!entry) continue
        found ||= query.queryKey.length === 3 || query.queryKey[3] === 'owner' // Others are the settings pages'.

        const wanted = owner && isOwn(query.queryKey, owner) ? figures : null
        const next = filled(entry, wanted)
        if (next === entry || (wanted && nousIsLoading(data.providers))) continue
        const providers = data.providers.map(other => (other === entry ? next : other))
        query.setState({ data: { ...data, providers } })
      }
      return found
    }

    const show = () => {
      if (filling) return // The cache reports the changes that this makes, too.
      filling = true
      let native = false
      try {
        native = fillIn()
      } catch {
        // Another Hermes than the one that this was written for.
      }
      filling = false

      const wanted = native ? '' : drawn
      if (wanted === labels) return
      labels = wanted
      // The same id takes the old labels' place. Hermes looks rows up again when this changes.
      ctx.register({ area: MODEL_MENU_ROW_AREA, id: 'balance', data: { decorate } })
    }

    const decorate = ({ provider, model }) => {
      if (provider !== PROVIDER) return null
      if (!opened) {
        // Hermes looks a row up when it draws it, so the list is open now.
        opened = true
        ctx.setTimeout(onOpen, 0)
      }
      if (!labels || onKanban()) return null
      const price = figures.pricing[model]
      const badge = price?.discount_percent
        ? `−${price.discount_percent}% ${price.input}/${price.output}`
        : figures.balance
      return badge ? { badge } : null
    }

    const draw = () => {
      stopWaiting?.()
      stopWaiting = null
      const now = Date.now()
      if (now - balanceAt >= SHOWN_MS) balance = ''
      if (now - pricesAt >= SHOWN_MS) prices = new Map()

      const pricing = {}
      const times = [balance && balanceAt + SHOWN_MS, prices.size && pricesAt + SHOWN_MS]
      for (const [model, phases] of prices) {
        for (const phase of phases) {
          times.push(phase.from, phase.until)
          if (now < phase.from || now >= phase.until) continue
          // Beside the discount and a thinking level, the price of cached input would leave no
          // room for the end of the name, which tells "Flash Ultrafast" from "Flash Eco".
          pricing[model] = phase.pricing?.discount_percent ? { ...phase.pricing, cache: null } : phase.pricing
        }
      }
      const next = Math.min(...times.filter(time => time > now))
      if (next < Infinity) stopWaiting = ctx.setTimeout(draw, next - now)

      const text = balance || Object.keys(pricing).length ? JSON.stringify([balance, pricing]) : ''
      if (text !== drawn) {
        drawn = text
        figures = text ? { balance, pricing } : null
      }
      show()
    }

    const check = () => {
      owner = currentOwner()
      const now = owner ? JSON.stringify([owner, gatewayActivationEpoch()]) : ''
      if (now !== route) {
        // Another agent's figures must not stay on screen, not even while the right ones load.
        route = now
        turn += 1
        askedAt = -Infinity
        balance = ''
        prices = new Map()
      }
      draw()
    }

    const ask = async (path, keep) => {
      const mine = turn
      const started = Date.now()
      let reply = null
      try {
        reply = await ctx.rest(path, { timeoutMs: 15_000 })
      } catch {
        // No backend, no key or no connection. All of them mean that there is no figure to show.
      }
      if (mine !== turn) return
      check()
      if (mine !== turn) return
      keep(reply, started)
      draw()
    }

    const keepBalance = (reply, started) => {
      balance = typeof reply?.balance === 'string' ? reply.balance : ''
      balanceAt = started
    }

    const keepPrices = (reply, started) => {
      prices = new Map()
      pricesAt = started - (Number(reply?.age_ms) || 0)
      for (const [model, phases] of Object.entries(reply?.prices ?? {})) {
        if (!Array.isArray(phases)) continue
        prices.set(model, phases.map(({ from, until, pricing }) => ({ from: from ?? 0, until: until ?? Infinity, pricing })))
      }
    }

    const onOpen = () => {
      opened = false
      check()
      if (!route || Date.now() - askedAt < JUST_READ_MS) return
      askedAt = Date.now()
      void ask('/balance', keepBalance)
      void ask('/prices', keepPrices)
    }

    for (const name of ['activeSessionId', 'connectionId', 'focusedSessionId', 'focusedSessionOwner', 'gateway', 'profile']) {
      const state = host.state[name]
      if (state) ctx.onDispose(state.listen(check))
    }
    // Hermes replaces a list each time that it reads it again. This runs before the new one is drawn.
    const stopWatching = sdk.queryClient?.getQueryCache?.().subscribe(({ query, type }) => {
      if (query?.queryKey?.[0] === 'model-options' && (type === 'added' || type === 'updated')) show()
    })
    ctx.onDispose(() => {
      turn += 1
      stopWatching?.()
      figures = null
      try {
        fillIn()
      } catch {
        // Then nothing was filled in, either.
      }
    })
    check()
  }
}

// Runs desktop/plugin.js against stand-ins for the parts of Hermes' plugin SDK that it uses.
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { beforeEach, mock, test } from 'node:test'

const asModule = source => 'data:text/javascript,' + encodeURIComponent(source)
const SDK = `
  export const MODEL_MENU_ROW_AREA = 'modelMenu.row'
  export const host = globalThis.sdkHost
  export const gatewayActivationEpoch = () => globalThis.sdkEpoch
`
const SOURCE = await readFile(new URL('../desktop/plugin.js', import.meta.url), 'utf8')
const load = async sdk =>
  (await import(asModule(SOURCE.replace("'@hermes/plugin-sdk'", () => JSON.stringify(asModule(sdk)))))).default

function atom(value) {
  const listeners = new Set()
  return {
    get: () => value,
    set(next) { value = next; listeners.forEach(fn => fn()) },
    listen(fn) { listeners.add(fn); return () => listeners.delete(fn) },
    listeners
  }
}

/** TanStack Query's cache, as far as it matters here: it reports every change at once. */
class QueryCache {
  queries = []
  listeners = new Set()
  getQueryCache() { return this }
  subscribe(fn) { this.listeners.add(fn); return () => this.listeners.delete(fn) }
  findAll({ queryKey }) { return this.queries.filter(query => queryKey.every((part, i) => query.queryKey[i] === part)) }
  add(queryKey, data) {
    const report = type => this.listeners.forEach(fn => fn({ query, type }))
    const query = {
      queryKey,
      state: { data },
      changes: 0,
      setState(change) {
        query.state = { ...query.state, ...change }
        query.changes += 1
        report('updated')
      }
    }
    this.queries.push(query)
    report('added')
    return query
  }
}

const state = {
  activeSessionId: atom(null),
  connectionId: atom('local'),
  focusedSessionId: atom(null),
  focusedSessionOwner: atom({ connectionId: 'local', profile: 'default' }),
  gateway: atom('open'),
  profile: atom('default')
}
globalThis.sdkHost = { state }
globalThis.sdkEpoch = 1
const plugin = await load(SDK + 'export const queryClient = { getQueryCache: () => globalThis.sdkCache }')
const pluginInOldHermes = await load(SDK)

const MINUTE = 60_000
const PLAIN = 'openai/gpt-5.4-mini'
const FAST = 'deepseek/deepseek-v4.1-flash-ultrafast'
const SANTA = 'deepseek/deepseek-v4.1-flash-santa'
const price = (input, output, discount_percent) => ({ input, output, cache: null, free: false, ...(discount_percent && { discount_percent }) })
const always = pricing => [{ from: null, until: null, pricing }]
const PRICES = { [PLAIN]: always(price('$0.75', '$4.50')), [FAST]: always(price('$0.18', '$0.72', 70)) }
const NOW_PRICED = { [PLAIN]: price('$0.75', '$4.50'), [FAST]: price('$0.18', '$0.72', 70) }

const OPENROUTER = { slug: 'openrouter', name: 'OpenRouter', models: ['a/b'], pricing: { 'a/b': price('$1.00', '$2.00') } }
const OPENGATEWAY = { slug: 'opengateway', name: 'OpenGateway', models: [PLAIN, FAST, SANTA] }
const catalog = (...rest) => ({ model: PLAIN, provider: 'opengateway', providers: [OPENROUTER, { ...OPENGATEWAY }, ...rest] })
const DRAFT = ['model-options', 'default', 'global', 'owner', 'local']

const settle = () => new Promise(resolve => setImmediate(resolve))
let app
let cache

function start({ balance = { default: '$12.34' }, prices = PRICES, using = plugin } = {}) {
  app = { asks: [], balance, prices, timers: [], disposers: [], row: null, registered: 0 }
  app.reply = path =>
    path === '/prices'
      ? { age_ms: 0, prices: app.prices }
      : { balance: app.balance[state.focusedSessionOwner.get()?.profile] ?? null }
  using.register({
    register(contribution) {
      assert.equal(contribution.area, 'modelMenu.row')
      app.row = contribution
      app.registered += 1
    },
    rest: async (path, options) => {
      assert.deepEqual(options, { timeoutMs: 15_000 })
      app.asks.push(path)
      return app.reply(path)
    },
    onDispose: fn => app.disposers.push(fn),
    setTimeout: (fn, ms) => {
      const timer = { fn, at: Date.now() + ms }
      app.timers.push(timer)
      return () => { app.timers = app.timers.filter(other => other !== timer) }
    }
  })
}

async function pass(ms) {
  const end = Date.now() + ms
  for (;;) {
    const timer = app.timers.filter(({ at }) => at <= end).sort((a, b) => a.at - b.at)[0]
    mock.timers.tick(Math.max(0, (timer?.at ?? end) - Date.now()))
    if (!timer) return
    app.timers = app.timers.filter(other => other !== timer)
    timer.fn()
    await settle()
  }
}

/** What Hermes does when the list opens: it looks up each row's label. */
const draw = () => [PLAIN, FAST, SANTA].map(model => app.row.data.decorate({ provider: 'opengateway', model, label: '' })?.badge ?? null)
async function open() {
  draw()
  await pass(0)
}
const NO_LABELS = [null, null, null]
const entry = query => query.state.data.providers.find(({ slug }) => slug === 'opengateway')
const heading = query => entry(query).name.replaceAll('\u200b', '')

beforeEach(() => {
  mock.timers.reset()
  mock.timers.enable({ apis: ['Date'], now: 1_800_000_000_000 })
  globalThis.location = { hash: '#/' }
  app?.disposers.forEach(fn => fn())
  state.activeSessionId.set(null)
  state.focusedSessionId.set(null)
  state.connectionId.set('local')
  state.focusedSessionOwner.set({ connectionId: 'local', profile: 'default' })
  state.gateway.set('open')
  globalThis.sdkEpoch = 1
  globalThis.sdkCache = cache = new QueryCache()
})

test("every price is in Hermes' own place, and the balance once beside the provider's name", async () => {
  const list = cache.add(DRAFT, catalog())
  start()
  draw()
  assert.equal(entry(list).pricing, undefined, 'the list does not wait')
  await pass(0)
  assert.deepEqual(entry(list).pricing, NOW_PRICED)
  assert.equal(heading(list), 'OpenGateway · $12.34')
  assert.deepEqual(draw(), NO_LABELS)

  const { providers, ...rest } = list.state.data
  assert.equal(providers[0], OPENROUTER, "another provider's entry is not touched")
  assert.deepEqual(rest, { model: PLAIN, provider: 'opengateway' })
  assert.deepEqual(entry(list).models, OPENGATEWAY.models)
  assert.deepEqual(entry(list).aliases, ['OpenGateway'], 'Hermes still finds the provider by its name')
  assert.equal(app.row.data.decorate({ provider: 'openrouter', model: 'a/b', label: '' }), null)
})

test('a search for a version number does not match the balance', async () => {
  const list = cache.add(DRAFT, catalog())
  start({ balance: { default: '$14.10' } })
  await open()
  assert.equal(heading(list), 'OpenGateway · $14.10')
  assert.ok(!entry(list).name.includes('4.1'))
  assert.ok(entry(list).name.startsWith('OpenGateway'))
})

test('figures are read when the list opens, once for all rows, and never while it is closed', async () => {
  const list = cache.add(DRAFT, catalog())
  start()
  await pass(60 * MINUTE)
  assert.deepEqual(app.asks, [])

  for (let i = 0; i < 30; i += 1) draw()
  await pass(0)
  assert.deepEqual(app.asks, ['/balance', '/prices'])
  await pass(MINUTE - 1)
  await open()
  assert.equal(app.asks.length, 2, 'figures read within the last minute are used again')

  // The old ones stay until the new ones are here.
  await pass(1)
  app.balance.default = '$12.30'
  app.prices = { [FAST]: always(price('$0.12', '$0.48', 80)) }
  draw()
  assert.equal(heading(list), 'OpenGateway · $12.34')
  assert.deepEqual(entry(list).pricing, NOW_PRICED)
  await pass(0)
  assert.equal(heading(list), 'OpenGateway · $12.30')
  assert.deepEqual(entry(list).pricing, { [FAST]: price('$0.12', '$0.48', 80) })
  assert.equal(app.asks.length, 4)
  await pass(60 * MINUTE)
  assert.equal(app.asks.length, 4)
})

test('a discounted model makes room for its name by leaving out the price of cached input', async () => {
  const list = cache.add(DRAFT, catalog())
  start({
    prices: {
      [PLAIN]: always({ ...price('$0.75', '$4.50'), cache: '$0.075' }),
      [FAST]: always({ ...price('$0.18', '$0.72', 70), cache: '$0.0036', was_input: '$0.60', was_output: '$2.40' })
    }
  })
  await open()
  assert.deepEqual(entry(list).pricing, {
    [PLAIN]: { ...price('$0.75', '$4.50'), cache: '$0.075' },
    [FAST]: { ...price('$0.18', '$0.72', 70), was_input: '$0.60', was_output: '$2.40' }
  })
})

test('unchanged figures leave the list as it is', async () => {
  const list = cache.add(DRAFT, catalog())
  start()
  await open()
  const { data } = list.state
  await pass(MINUTE)
  await open()
  assert.equal(app.asks.length, 4)
  assert.equal(list.state.data, data)
})

test('an announced change shows at its time, without another read', async () => {
  const list = cache.add(DRAFT, catalog())
  const change = Date.now() + 90_500
  const later = price('$0.36', '$1.44', 40)
  start({
    prices: {
      [FAST]: [{ from: null, until: change, pricing: NOW_PRICED[FAST] }, { from: change, until: change + 2 * MINUTE, pricing: later }],
      [SANTA]: [{ from: null, until: change, pricing: price('$0.003', '$0.012', 99) }, { from: change, until: null, pricing: price('$0.30', '$1.20') }]
    }
  })
  await open()
  assert.deepEqual(entry(list).pricing, { [FAST]: NOW_PRICED[FAST], [SANTA]: price('$0.003', '$0.012', 99) })
  await pass(change - Date.now() - 1)
  assert.deepEqual(entry(list).pricing[FAST], NOW_PRICED[FAST])
  await pass(1)
  assert.deepEqual(entry(list).pricing, { [FAST]: later, [SANTA]: price('$0.30', '$1.20') })
  await pass(2 * MINUTE)
  assert.deepEqual(entry(list).pricing, { [SANTA]: price('$0.30', '$1.20') }, 'after the last announced price, none is known')
  assert.equal(app.asks.length, 2)
})

test('a list that Hermes reads again has the figures before anyone sees it', async () => {
  const list = cache.add(DRAFT, catalog())
  start()
  await open()
  const seen = []
  cache.subscribe(() => seen.push(heading(list)))
  list.setState({ data: catalog() })
  assert.deepEqual([...new Set(seen)], ['OpenGateway · $12.34'])
  assert.deepEqual(entry(list).pricing, NOW_PRICED)

  // So does a list that is loaded later, such as that of the next chat.
  state.focusedSessionId.set('chat-2')
  assert.equal(heading(cache.add(['model-options', 'default', 'chat-2', 'owner', 'local'], catalog())), 'OpenGateway · $12.34')
  assert.deepEqual(app.asks, ['/balance', '/prices'])
})

test('a copy that Hermes makes of a filled list does not name the balance twice', async () => {
  const list = cache.add(DRAFT, catalog())
  start()
  await open()
  const copy = () => ({ ...list.state.data, providers: list.state.data.providers.map(({ usage, ...row }) => row) })
  list.setState({ data: copy() })
  app.balance.default = '$11.00'
  await pass(MINUTE)
  await open()
  assert.equal(heading(list), 'OpenGateway · $11.00')
  assert.deepEqual(entry(list).aliases, ['OpenGateway'])
})

test('a figure that can no longer be read goes away, and the other one stays', async () => {
  const list = cache.add(DRAFT, catalog())
  start()
  const good = app.reply
  for (const broken of [() => null, () => ({ balance: 5, prices: null }), () => { throw new Error('404') }]) {
    await open()
    assert.deepEqual([heading(list), entry(list).pricing], ['OpenGateway · $12.34', NOW_PRICED])
    app.reply = path => (path === '/balance' ? broken() : good(path))
    await pass(MINUTE)
    await open()
    assert.deepEqual([entry(list).name, entry(list).pricing], ['OpenGateway', NOW_PRICED])
    app.reply = path => (path === '/prices' ? broken() : good(path))
    await pass(MINUTE)
    await open()
    assert.deepEqual([heading(list), entry(list).pricing], ['OpenGateway · $12.34', {}])
    app.reply = broken
    await pass(MINUTE)
    await open()
    assert.deepEqual([entry(list).name, entry(list).pricing], ['OpenGateway', undefined])
    app.reply = good
    await pass(MINUTE)
  }
})

test('a figure older than ten minutes is not shown, counting the time it spent in the backend', async () => {
  const list = cache.add(DRAFT, catalog())
  start()
  app.reply = path => (path === '/prices' ? { age_ms: 40_000, prices: PRICES } : { balance: '$12.34' })
  await open()
  await pass(10 * MINUTE - 40_001)
  assert.deepEqual(entry(list).pricing, NOW_PRICED)
  await pass(1)
  assert.deepEqual(entry(list).pricing, {})
  assert.equal(heading(list), 'OpenGateway · $12.34')
  await pass(40_000)
  assert.deepEqual(list.state.data, { ...catalog(), providers: [OPENROUTER, { ...OPENGATEWAY, aliases: undefined, pricing: undefined }] })
})

test('another agent never sees the previous figures, not even while its own load', async () => {
  const mine = cache.add(DRAFT, catalog())
  const works = cache.add(['model-options', 'work', 'global', 'owner', 'local'], catalog())
  start({ balance: { default: '$12.34', work: '$3.00' } })
  await open()
  assert.deepEqual([heading(mine), heading(works)], ['OpenGateway · $12.34', 'OpenGateway'])
  assert.equal(entry(works).pricing, undefined)

  const waiting = []
  const good = app.reply
  app.reply = path => { const answer = good(path); return new Promise(resolve => waiting.push(() => resolve(answer))) }
  await pass(MINUTE)
  await open()
  assert.equal(waiting.length, 2)
  state.focusedSessionOwner.set({ connectionId: 'local', profile: 'work' })
  assert.deepEqual([heading(mine), heading(works)], ['OpenGateway', 'OpenGateway'])
  waiting.splice(0).forEach(answer => answer())
  await settle()
  assert.deepEqual([heading(mine), heading(works)], ['OpenGateway', 'OpenGateway'], 'an answer from before the switch is dropped')
  app.reply = good
  await open()
  assert.deepEqual([heading(mine), heading(works)], ['OpenGateway', 'OpenGateway · $3.00'])

  // The same agent name on another machine is another account, and so is another backend behind the same name.
  state.focusedSessionOwner.set({ connectionId: 'nas', profile: 'work' })
  assert.equal(heading(works), 'OpenGateway')
  state.focusedSessionOwner.set({ connectionId: 'local', profile: 'work' })
  await open()
  assert.equal(heading(works), 'OpenGateway · $3.00')
  app.reply = path => new Promise(resolve => waiting.push(() => resolve(good(path))))
  await pass(MINUTE)
  await open()
  globalThis.sdkEpoch = 2 // Nothing tells the plugin about this one.
  waiting.splice(0).forEach(answer => answer())
  await settle()
  assert.equal(heading(works), 'OpenGateway')
})

test('of all cached lists, only those of the agent and the chat in focus are filled in', async () => {
  state.focusedSessionId.set('chat-1')
  const own = [
    ['model-options', 'default', 'global'],
    DRAFT,
    // The window can still be on another agent than the chat in it.
    ['model-options', 'work', 'chat-1', 'owner', 'local']
  ].map(key => cache.add(key, catalog()))
  const others = [
    ['model-options', 'default', 'chat-2', 'owner', 'local'],
    ['model-options', 'default', 'global', 'owner', 'nas'],
    ['model-options', 'work', 'global', 'owner', 'local'],
    ['model-options', 'delegation', 'default'],
    ['model-options', 'global'],
    ['model-options', 'global', 'local', 'default'],
    ['another-list', 'default', 'global']
  ].map(key => cache.add(key, catalog()))
  const empty = cache.add(['model-options', 'default', 'global', 'owner', ''], undefined)
  start()
  await open()
  assert.deepEqual(own.map(heading), Array(3).fill('OpenGateway · $12.34'))
  assert.deepEqual(others.map(({ changes }) => changes), Array(7).fill(0))
  assert.equal(empty.changes, 0)

  // Moving on to another chat of the same agent takes the figures along.
  state.focusedSessionId.set('chat-2')
  assert.deepEqual([heading(own[2]), heading(others[0])], ['OpenGateway', 'OpenGateway · $12.34'])
  assert.equal(app.asks.length, 2)
})

test('nothing is asked or shown while the owner of the chat is unknown or the gateway is down', async () => {
  const list = cache.add(DRAFT, catalog())
  start()
  for (const [away, back] of [
    [() => state.focusedSessionOwner.set(null), () => state.focusedSessionOwner.set({ connectionId: 'local', profile: 'default' })],
    [() => state.gateway.set('closed'), () => state.gateway.set('open')]
  ]) {
    app.asks = []
    await open()
    assert.equal(heading(list), 'OpenGateway · $12.34')
    away()
    assert.equal(heading(list), 'OpenGateway')
    await open()
    assert.deepEqual(app.asks, ['/balance', '/prices'])
    back()
  }
})

test('prices that Hermes has itself stay as they are', async () => {
  const own = { [PLAIN]: price('$1.00', '$1.00') }
  const list = cache.add(DRAFT, { providers: [{ ...OPENGATEWAY, pricing: own, aliases: ['og'] }] })
  start()
  await open()
  assert.equal(entry(list).pricing, own)
  assert.deepEqual(entry(list).aliases, ['og', 'OpenGateway'])
  assert.equal(heading(list), 'OpenGateway · $12.34')
})

test("a list is left alone while Hermes still waits for Nous' prices", async () => {
  const nous = { slug: 'nous', name: 'Nous Portal', usage_multipliers: { a: 1 }, pricing_pending: true }
  const list = cache.add(DRAFT, catalog(nous))
  start()
  await open()
  assert.equal(list.changes, 0)
  assert.deepEqual(draw(), NO_LABELS)
  list.setState({ data: catalog({ ...nous, pricing_pending: false }) })
  assert.equal(heading(list), 'OpenGateway · $12.34')

  // Another agent's figures go away also then.
  list.setState({ data: { ...list.state.data, providers: list.state.data.providers.map(row => (row.slug === 'nous' ? nous : row)) } })
  state.focusedSessionOwner.set({ connectionId: 'local', profile: 'work' })
  assert.equal(heading(list), 'OpenGateway')
})

test('switching the plugin off puts everything back, and a late answer changes nothing', async () => {
  const list = cache.add(DRAFT, catalog())
  start()
  await open()
  const waiting = []
  app.reply = () => new Promise(resolve => waiting.push(() => resolve({ balance: '$9.99', prices: PRICES })))
  await pass(MINUTE)
  await open()
  const registered = app.registered
  app.disposers.forEach(fn => fn())
  app.timers = [] // Hermes stops these itself.
  waiting.forEach(answer => answer())
  await settle()
  assert.equal(entry(list).name, 'OpenGateway')
  assert.equal(entry(list).pricing, undefined)
  assert.equal(app.registered, registered)
  assert.deepEqual(app.timers, [])
  assert.equal(cache.listeners.size, 0)
  assert.ok(Object.values(state).every(({ listeners }) => listeners.size === 0))
})

// --- A Hermes in which the list can't be filled in ------------------------------------------

test('without the list, discounted models carry their price as a label and the others the balance', async () => {
  for (const [using, prepare] of [
    [pluginInOldHermes, () => cache.add(DRAFT, catalog())],
    [plugin, () => {}],
    [plugin, () => cache.add(['model-options', { profile: 'default' }], catalog())],
    [plugin, () => { cache.findAll = () => { throw new Error('gone') } }]
  ]) {
    app?.disposers.forEach(fn => fn())
    globalThis.sdkCache = cache = new QueryCache()
    prepare()
    start({ using })
    assert.deepEqual(draw(), NO_LABELS)
    await pass(0)
    assert.deepEqual(draw(), ['$12.34', '−70% $0.18/$0.72', '$12.34'])
    assert.equal(app.row.data.decorate({ provider: 'openrouter', model: 'a/b', label: '' }), null)

    const { registered } = app
    await pass(MINUTE)
    await open()
    assert.equal(app.registered, registered, 'unchanged labels are not drawn again')
    app.balance.default = null
    await pass(MINUTE)
    await open()
    assert.deepEqual(draw(), [null, '−70% $0.18/$0.72', null])
    assert.equal(app.registered, registered + 1)
    location.hash = '#/kanban?board=main'
    assert.deepEqual(draw(), NO_LABELS, "the Kanban board's list is the default agent's")
    location.hash = '#/'
    state.focusedSessionOwner.set({ connectionId: 'local', profile: 'work' })
    assert.deepEqual(draw(), NO_LABELS)
    state.focusedSessionOwner.set({ connectionId: 'local', profile: 'default' })
  }
})

test('the labels make way as soon as there is a list to fill in', async () => {
  start()
  await open()
  assert.deepEqual(draw(), ['$12.34', '−70% $0.18/$0.72', '$12.34'])
  const list = cache.add(DRAFT, catalog())
  assert.equal(heading(list), 'OpenGateway · $12.34')
  assert.deepEqual(draw(), NO_LABELS)
})

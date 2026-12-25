// Runs desktop/plugin.js against stand-ins for the parts of Hermes' plugin SDK that it uses.
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { beforeEach, mock, test } from 'node:test'

const SDK = 'data:text/javascript,' + encodeURIComponent(`
  export const MODEL_MENU_ROW_AREA = 'modelMenu.row'
  export const host = globalThis.sdkHost
  export const gatewayActivationEpoch = () => globalThis.sdkEpoch
`)
const SOURCE = (await readFile(new URL('../desktop/plugin.js', import.meta.url), 'utf8'))
  .replace("'@hermes/plugin-sdk'", () => JSON.stringify(SDK))

const MINUTE = 60_000
const OPENGATEWAY = { provider: 'opengateway', model: 'z-ai/glm-5.3-flash-ultrafast', label: 'GLM 5.3 Flash' }

function atom(value) {
  const listeners = new Set()
  return {
    get: () => value,
    set(next) { value = next; listeners.forEach(fn => fn()) },
    listen(fn) { listeners.add(fn); return () => listeners.delete(fn) },
    listeners
  }
}

const state = {
  connectionId: atom('local'),
  focusedSessionOwner: atom({ connectionId: 'local', profile: 'default' }),
  gateway: atom('open'),
  profile: atom('default')
}
globalThis.sdkHost = { state }
globalThis.sdkEpoch = 1
const { default: plugin } = await import('data:text/javascript,' + encodeURIComponent(SOURCE))

const settle = () => new Promise(resolve => setImmediate(resolve))
let app

function start(balances, reply) {
  app = {
    balances, calls: [], priceReads: 0, prices: null, events: {}, timers: [], windowEvents: {}, disposers: [],
    row: null, registered: 0
  }
  app.reply = reply ?? (() => ({ balance: app.balances[state.focusedSessionOwner.get()?.profile] ?? null }))
  app.priceReply = () => ({ age_ms: 0, prices: app.prices })
  plugin.register({
    register(contribution) {
      assert.equal(contribution.area, 'modelMenu.row')
      app.row = contribution
      app.registered += 1
      return () => { app.row = null }
    },
    rest: async (path, options) => {
      if (path === '/prices') {
        app.priceReads += 1
        return app.priceReply()
      }
      app.calls.push([path, options])
      return app.reply()
    },
    onDispose: fn => app.disposers.push(fn),
    onEvent: (type, fn) => { app.events[type] = fn },
    setInterval: (fn, ms) => app.timers.push({ fn, ms, at: Date.now() + ms }),
    setTimeout: (fn, ms) => {
      const timer = { fn, at: Date.now() + ms }
      app.timers.push(timer)
      return () => { app.timers = app.timers.filter(other => other !== timer) }
    },
    addEventListener: (target, type, fn) => { app.windowEvents[type] = fn }
  })
}
const badge = (row = OPENGATEWAY) => app.row?.data.decorate(row)?.badge ?? null
async function pass(ms) {
  const end = Date.now() + ms
  for (;;) {
    const timer = app.timers.filter(({ at }) => at <= end).sort((a, b) => a.at - b.at)[0]
    mock.timers.tick(Math.max(0, (timer?.at ?? end) - Date.now()))
    if (!timer) return
    if (timer.ms) timer.at += timer.ms
    else app.timers = app.timers.filter(other => other !== timer)
    timer.fn()
    await settle()
  }
}

beforeEach(() => {
  mock.timers.reset()
  mock.timers.enable({ apis: ['Date'], now: 1_800_000_000_000 })
  globalThis.window = {}
  globalThis.document = { visibilityState: 'visible' }
  globalThis.location = { hash: '#/' }
  app?.disposers.forEach(fn => fn())
  state.connectionId.set('local')
  state.focusedSessionOwner.set({ connectionId: 'local', profile: 'default' })
  state.gateway.set('open')
})

test('every OpenGateway model carries the balance, and no other model does', async () => {
  start({ default: '$12.34' })
  assert.equal(badge(), null, 'nothing is shown before the first answer')
  await settle()
  assert.equal(badge(), '$12.34')
  assert.equal(badge({ ...OPENGATEWAY, provider: 'openrouter' }), null)
  assert.equal(badge({ ...OPENGATEWAY, provider: 'anthropic' }), null)
  assert.deepEqual(app.calls, [['/balance', { timeoutMs: 15_000 }]])
})

test('looking a row up does not read the balance', async () => {
  start({ default: '$12.34' })
  await settle()
  for (let i = 0; i < 100; i += 1) badge()
  assert.equal(app.calls.length, 1)
})

test('another agent never sees the previous balance, not even while its own loads', async () => {
  start({ default: '$12.34', work: '$3.00' })
  await settle()
  state.focusedSessionOwner.set({ connectionId: 'local', profile: 'work' })
  assert.equal(badge(), null)
  await settle()
  assert.equal(badge(), '$3.00')

  // The same agent name on another machine is another account.
  app.balances.work = null
  state.focusedSessionOwner.set({ connectionId: 'nas', profile: 'work' })
  await settle()
  assert.equal(badge(), null)
})

test('an answer that arrives after a switch is dropped', async () => {
  const waiting = []
  start({}, () => new Promise(resolve => waiting.push(resolve)))
  state.focusedSessionOwner.set({ connectionId: 'local', profile: 'work' })
  assert.equal(waiting.length, 2)
  waiting[1]({ balance: '$3.00' })
  await settle()
  waiting[0]({ balance: '$12.34' })
  await settle()
  assert.equal(badge(), '$3.00')
})

test('nothing is shown or asked while the owner of the chat is unknown or the gateway is down', async () => {
  start({ default: '$12.34' })
  await settle()
  state.focusedSessionOwner.set(null)
  assert.equal(badge(), null)
  await pass(3 * MINUTE)
  assert.equal(app.calls.length, 1)
  state.focusedSessionOwner.set({ connectionId: 'local', profile: 'default' })
  await settle()
  assert.equal(badge(), '$12.34')
  state.gateway.set('closed')
  assert.equal(badge(), null)
})

test('a failed read takes the old balance away, and the next minute tries again', async () => {
  start({ default: '$12.34' })
  await settle()
  app.balances.default = null
  await pass(5 * MINUTE)
  assert.equal(badge(), null)
  app.balances.default = '$11.00'
  await pass(MINUTE)
  assert.equal(badge(), '$11.00')

  app.reply = () => { throw new Error('offline') }
  await pass(5 * MINUTE)
  assert.equal(badge(), null)
})

test('it asks every five minutes, and within a minute of a chat reply', async () => {
  start({ default: '$12.34' })
  await settle()
  await pass(4 * MINUTE)
  assert.equal(app.calls.length, 1)
  await pass(MINUTE)
  assert.equal(app.calls.length, 2)
  app.balances.default = '$12.30'
  app.events['message.complete']()
  assert.equal(app.calls.length, 2)
  const before = app.registered
  await pass(MINUTE)
  assert.equal(badge(), '$12.30')
  assert.equal(app.calls.length, 3)
  await pass(5 * MINUTE)
  assert.equal(app.calls.length, 4)
  assert.equal(app.registered, before + 1, 'an unchanged amount does not redraw the list')
})

test('a hidden window asks nothing, and drops its balance after ten minutes', async () => {
  start({ default: '$12.34' })
  await settle()
  document.visibilityState = 'hidden'
  await pass(10 * MINUTE)
  assert.equal(badge(), '$12.34')
  await pass(MINUTE)
  assert.equal(badge(), null)
  assert.equal(app.calls.length, 1)
  document.visibilityState = 'visible'
  app.windowEvents.focus()
  await settle()
  assert.equal(badge(), '$12.34')
})

test("the Kanban board's picker, which lists the default agent's models, shows no balance", async () => {
  start({ default: '$12.34' })
  await settle()
  location.hash = '#/kanban?board=main'
  assert.equal(badge(), null)
  location.hash = '#/'
  assert.equal(badge(), '$12.34')
})

// --- Prices -------------------------------------------------------------------------------

const ULTRAFAST = { provider: 'opengateway', model: 'deepseek/deepseek-v4.1-flash-ultrafast', label: 'DeepSeek' }
const SANTA = { provider: 'opengateway', model: 'deepseek/deepseek-v4.1-flash-santa', label: 'DeepSeek' }
const SALE = '−70% $0.18/$0.72'

/** What opening the list shows for a row, once the read that this starts has come back. */
async function open(row = ULTRAFAST) {
  badge(row)
  await pass(0)
  return badge(row)
}

test('a discounted model shows its price, and every other model keeps the balance', async () => {
  start({ default: '$12.34' })
  app.prices = { [ULTRAFAST.model]: [[null, null, SALE]] }
  await settle()
  assert.equal(badge(ULTRAFAST), '$12.34', 'the list does not wait for a price')
  await pass(0)
  assert.equal(badge(ULTRAFAST), SALE)
  assert.equal(badge(), '$12.34')
  assert.equal(badge({ ...ULTRAFAST, provider: 'openrouter' }), null)

  app.balances.default = null
  await pass(5 * MINUTE)
  assert.equal(badge(ULTRAFAST), SALE, 'a price does not depend on the balance')
  assert.equal(badge(), null)
})

test('prices are read when the list opens, once for all rows, and never while it is closed', async () => {
  start({ default: '$12.34' })
  app.prices = { [ULTRAFAST.model]: [[null, null, SALE]] }
  await pass(60 * MINUTE)
  assert.equal(app.priceReads, 0)

  for (let i = 0; i < 100; i += 1) badge(ULTRAFAST)
  await pass(0)
  assert.equal(app.priceReads, 1)
  await pass(MINUTE - 1000)
  await open()
  assert.equal(app.priceReads, 1, 'a price read within the last minute is used again')

  // The old price stays until the new one is here.
  await pass(MINUTE)
  app.prices = { [ULTRAFAST.model]: [[null, null, '−80% $0.12/$0.48']] }
  assert.equal(badge(ULTRAFAST), SALE)
  await pass(0)
  assert.equal(badge(ULTRAFAST), '−80% $0.12/$0.48')
  assert.equal(app.priceReads, 2)

  badge({ ...ULTRAFAST, provider: 'openrouter' })
  await pass(60 * MINUTE)
  assert.equal(app.priceReads, 2)
})

test('an announced change shows at its time, without another read', async () => {
  start({ default: '$12.34' })
  const change = Date.now() + 90_500
  app.prices = {
    [ULTRAFAST.model]: [[null, change, SALE], [change, change + 2 * MINUTE, '−40% $0.36/$1.44']],
    [SANTA.model]: [[null, change, '−99% $0.003/$0.012'], [change, null, '']]
  }
  assert.equal(await open(), SALE)
  assert.equal(badge(SANTA), '−99% $0.003/$0.012')
  const redrawn = app.registered

  // Rows of an open list are only looked up again when the plugin says that they changed.
  await pass(change - Date.now() - 1)
  assert.equal(app.registered, redrawn)
  await pass(1)
  assert.equal(app.registered, redrawn + 1)
  assert.equal(app.priceReads, 1)
  app.priceReply = () => new Promise(() => {})
  assert.equal(badge(ULTRAFAST), '−40% $0.36/$1.44')
  assert.equal(badge(SANTA), '$12.34', 'back at the list price it is a model like any other')

  // After the last price that was announced, none is known.
  await pass(2 * MINUTE)
  assert.equal(badge(ULTRAFAST), '$12.34')
  assert.equal(app.registered, redrawn + 2)
})

test('a computer that slept through both changes shows neither old price', async () => {
  start({ default: '$12.34' })
  const change = Date.now() + 2 * MINUTE
  app.prices = { [ULTRAFAST.model]: [[null, change, SALE], [change, change + 2 * MINUTE, '−40% $0.36/$1.44']] }
  assert.equal(await open(), SALE)
  mock.timers.tick(5 * MINUTE) // The clock moves on, but no timer has run yet.
  assert.equal(badge(ULTRAFAST), '$12.34')
})

test('a price that can no longer be read goes away', async () => {
  start({ default: '$12.34' })
  app.prices = { [ULTRAFAST.model]: [[null, null, SALE]] }
  assert.equal(await open(), SALE)
  for (const broken of [
    () => ({ prices: null }),
    () => { throw new Error('404') },
    () => ({ age_ms: 0, prices: { [ULTRAFAST.model]: 'odd' } })
  ]) {
    const good = app.priceReply
    app.priceReply = broken
    await pass(MINUTE)
    assert.equal(badge(ULTRAFAST), SALE)
    await pass(0)
    assert.equal(badge(ULTRAFAST), '$12.34')
    app.priceReply = good
    await pass(MINUTE)
    assert.equal(await open(), SALE)
  }
})

test('a price older than ten minutes is not shown, counting the time it spent in the backend', async () => {
  start({ default: '$12.34' })
  app.prices = { [ULTRAFAST.model]: [[null, null, SALE]] }
  app.priceReply = () => ({ age_ms: 40_000, prices: app.prices })
  assert.equal(await open(), SALE)
  const redrawn = app.registered
  await pass(10 * MINUTE - 40_001)
  assert.equal(app.registered, redrawn)
  await pass(1)
  assert.equal(app.registered, redrawn + 1, 'an open list is told, and so reads the price again')
  assert.equal(badge(ULTRAFAST), '$12.34')
  await pass(0)
  assert.equal(badge(ULTRAFAST), SALE)
  assert.equal(app.priceReads, 2)
})

test('another agent never sees the previous prices, and an open list reads its own', async () => {
  start({ default: '$12.34', work: '$3.00' })
  app.prices = { [ULTRAFAST.model]: [[null, null, SALE]] }
  assert.equal(await open(), SALE)

  const waiting = []
  app.priceReply = () => new Promise(resolve => waiting.push(resolve))
  await pass(MINUTE)
  badge(ULTRAFAST)
  await pass(0)
  const redrawn = app.registered
  state.focusedSessionOwner.set({ connectionId: 'local', profile: 'work' })
  assert.ok(app.registered > redrawn)
  assert.equal(badge(ULTRAFAST), null)
  await pass(0)
  assert.equal(waiting.length, 2)
  waiting[1]({ age_ms: 0, prices: { [ULTRAFAST.model]: [[null, null, '−50% $0.30/$1.20']] } })
  await settle()
  waiting[0]({ age_ms: 0, prices: app.prices })
  await settle()
  assert.equal(badge(ULTRAFAST), '−50% $0.30/$1.20')
})

test('no price is read or shown for an unknown agent, a hidden window or the Kanban board', async () => {
  start({ default: '$12.34' })
  app.prices = { [ULTRAFAST.model]: [[null, null, SALE]] }
  await settle()
  for (const [away, back] of [
    [() => state.gateway.set('closed'), () => state.gateway.set('open')],
    [() => state.focusedSessionOwner.set(null), () => state.focusedSessionOwner.set({ connectionId: 'local', profile: 'default' })],
    [() => { document.visibilityState = 'hidden' }, () => { document.visibilityState = 'visible' }],
    [() => { location.hash = '#/kanban' }, () => { location.hash = '#/' }]
  ]) {
    away()
    assert.notEqual(await open(), SALE)
    assert.equal(app.priceReads, 0)
    back()
    await settle()
  }
  assert.equal(await open(), SALE)
})

test('an answer that arrives after the plugin was switched off changes nothing', async () => {
  const waiting = []
  start({}, () => new Promise(resolve => waiting.push(() => resolve({ balance: '$12.34' }))))
  app.priceReply = () => new Promise(resolve => waiting.push(() => resolve({ prices: { [ULTRAFAST.model]: [[null, null, SALE]] } })))
  await open()
  assert.equal(waiting.length, 2)
  app.disposers.forEach(fn => fn())
  const registered = app.registered
  waiting.forEach(answer => answer())
  await settle()
  assert.equal(app.registered, registered)
})

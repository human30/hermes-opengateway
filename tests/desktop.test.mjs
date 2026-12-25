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
  app = { balances, calls: [], events: {}, timers: [], windowEvents: {}, disposers: [], row: null, registered: 0 }
  app.reply = reply ?? (() => ({ balance: app.balances[state.focusedSessionOwner.get()?.profile] ?? null }))
  plugin.register({
    register(contribution) {
      assert.equal(contribution.area, 'modelMenu.row')
      app.row = contribution
      app.registered += 1
      return () => { app.row = null }
    },
    rest: async (path, options) => { app.calls.push([path, options]); return app.reply() },
    onDispose: fn => app.disposers.push(fn),
    onEvent: (type, fn) => { app.events[type] = fn },
    setInterval: (fn, ms) => app.timers.push({ fn, ms }),
    addEventListener: (target, type, fn) => { app.windowEvents[type] = fn }
  })
}
const badge = (row = OPENGATEWAY) => app.row?.data.decorate(row)?.badge ?? null
async function pass(ms) {
  for (let gone = 0; gone < ms; gone += MINUTE) {
    mock.timers.tick(MINUTE)
    app.timers.forEach(({ fn }) => fn())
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

test('looking a row up asks for nothing', async () => {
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
  await pass(MINUTE)
  assert.equal(badge(), '$12.30')
  assert.equal(app.calls.length, 3)
  assert.equal(app.registered, 2, 'an unchanged amount does not redraw the list')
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

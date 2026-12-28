import test from 'node:test'
import assert from 'node:assert/strict'
import { boxStyle, question, imageUrl, post } from './api.js'

test('non-square coordinate scaling', () => {
  assert.deepEqual(boxStyle([10, 20, 40, 60], 100, 200), {left:'10%',top:'10%',width:'30%',height:'20%'})
})
test('references must be relative', () => {
  assert.equal(imageUrl('../other'), null)
  assert.equal(imageUrl('A/test 1.jpg'), '/kb/images/A/test%201.jpg')
})
test('detection is optional', () => {
  assert.deepEqual(question('a'), {query:'a'})
  assert.deepEqual(question('a', {disease_name:'b', confidence:0, bbox:[]}), {query:'a', disease_name:'b',confidence:0})
})
test('invalid responses surface to user', async t => {
  const fetch = t.mock.method(globalThis,'fetch', async () => Response.json({detail:'未配置'}, {status:503}))
  await assert.rejects(post('/api/detect',new File(['x'],'a.jpg')), /未配置/)
  assert.equal(fetch.mock.calls[0].arguments[1].body.get('file').name,'a.jpg')
  fetch.mock.mockImplementation(async () => Response.json({}))
  await assert.rejects(post('/kb/advice',{}),/格式异常/)
})

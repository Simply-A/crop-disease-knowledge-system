<script setup>
import { ref, computed, reactive, onUnmounted } from 'vue'
import { Sprout, ScanLine, UploadCloud, RefreshCw, X, ListChecks, BookOpen, Images, Send, Search, Info, LoaderCircle, ImagePlus, Check } from 'lucide-vue-next'
import { post, boxStyle, imageUrl, question } from './api.js'

function resource(endpoint) {
  const state = reactive({ data: null, error: '', busy: false })
  let active
  function reset() {
    active?.abort()
    active = null
    Object.assign(state, { data: null, error: '', busy: false })
  }
  async function run(payload) {
    reset()
    const controller = active = new AbortController()
    state.busy = true
    const timer = setTimeout(() => controller.abort(), 120000)
    try {
      const value = await post(endpoint, payload, controller.signal)
      if (active === controller) state.data = value
    } catch (err) {
      if (active === controller) state.error = controller.signal.aborted ? '请求超时' : err instanceof TypeError ? '连接失败，请检查本地服务' : err.message
    } finally {
      clearTimeout(timer)
      if (active === controller) state.busy = false
    }
  }
  onUnmounted(reset)
  return Object.assign(state, { run, reset })
}
const detect = resource('/api/detect')
const advice = resource('/kb/advice')
const cases = resource('/kb/search/image')
const picker = ref(), file = ref(), preview = ref(''), ready = ref(false), dragging = ref(false), warning = ref('')
const selected = ref(0), query = ref(''), asked = ref(''), linked = ref(true)
const boxes = computed(() => detect.data?.detections || [])
const current = computed(() => boxes.value[selected.value])
const healthy = item => item.disease_id === 'tomato_healthy'
const percent = n => `${(n * 100).toFixed(1)}%`
function clearAnswer() {
  advice.reset()
  asked.value = ''
}
function clearFile() {
  if (preview.value) URL.revokeObjectURL(preview.value)
  preview.value = ''
  file.value = null
  ready.value = false
  warning.value = ''
  detect.reset()
  cases.reset()
  clearAnswer()
  selected.value = 0
  linked.value = true
}
onUnmounted(() => URL.revokeObjectURL(preview.value))
function load(next) {
  dragging.value = false
  if (!next) return
  if (next.size > 10 * 1024 * 1024) {
    warning.value = '图片超过 10 MB，请压缩后再试。'
    return
  }
  if (!['image/jpeg','image/png','image/webp'].includes(next.type) || !next.size) {
    warning.value = '请选择有效的照片文件，如 JPG、PNG。'
    return
  }
  clearFile()
  file.value = next
  preview.value = URL.createObjectURL(next)
}
function select(i) {
  if (i !== selected.value || !linked.value) clearAnswer()
  selected.value = i
  linked.value = true
}
function scan() {
  clearAnswer()
  selected.value = 0
  linked.value = true
  detect.run(file.value)
}
function ask(text) {
  if (!text.trim()) return
  asked.value = text.trim()
  advice.run(question(asked.value, linked.value && current.value))
}
</script>

<template>
  <header><nav><b class="logo"><Sprout /></b><strong>青穗植诊</strong><span class="divider"></span>番茄工作台<small class="local">本地服务模式</small></nav></header>
  <main>
    <section class="hero">
      <div><small>番茄植保　/　图像辅助识别</small><h1>番茄病害检测</h1><p>上传叶片照片，查看病斑位置，结合知识库进一步判断。</p></div>
      <svg viewBox="0 0 330 165" aria-hidden="true">
        <defs><linearGradient id="fruit" x2=".4" y2="1"><stop stop-color="#ff9564"/><stop offset="1" stop-color="#e65339"/></linearGradient></defs>
        <circle cx="177" cy="100" r="95" fill="#fff" opacity=".46"/>
        <g fill="none" stroke="#80a58d" opacity=".42"><circle cx="177" cy="100" r="115"/><circle cx="177" cy="100" r="125"/></g>
        <path fill="#519773" d="M166 95Q65 116 53 33Q144 23 166 95M183 92Q174 20 263 13Q266 83 183 92"/>
        <path fill="#96ba65" d="M206 120Q245 58 315 86Q272 145 206 120M116 132Q55 75 9 104Q41 150 116 132"/>
        <path d="M66 42L162 94M250 25L185 90M301 91L228 116M22 106L112 130" fill="none" stroke="#e6efbe" stroke-width="2"/>
        <path fill="url(#fruit)" d="M156 66C89 40 70 137 137 158C207 180 253 86 196 64Q179 58 156 66"/>
        <path fill="#23664d" d="M150 66Q138 47 110 52L139 68L114 86L152 76L170 97L168 74L205 79L175 64L192 48L161 61Q155 36 170 21L161 17Q142 42 150 66"/>
        <path d="M112 94Q106 105 110 115" stroke="#ffbc90" stroke-width="7" stroke-linecap="round" fill="none"/>
        <g transform="translate(205 124) rotate(16)"><circle r="38" fill="url(#fruit)"/><path fill="#347653" d="M-7 -33L-24 -43L-15 -30L-32 -20L-7 -24L6 -10L4 -26L25 -28L5 -35L7 -49Z"/></g>
      </svg>
    </section>
    <div class="grid">
      <section class="card">
        <div class="row"><h2><ScanLine/>图像检测</h2><button v-if="file" class="link" @click="picker.click()"><RefreshCw/>换图</button></div>
        <input hidden ref="picker" type="file" accept="image/*" @change="load($event.target.files[0]); $event.target.value=''">
        <div class="stage" :class="{ dragging, filled:file }" @dragover.prevent="dragging=true" @dragleave="dragging=false" @drop.prevent="load($event.dataTransfer.files[0])">
          <button v-if="!file" class="drop" @click="picker.click()"><span><UploadCloud/></span>点击上传或拖入照片<small>建议使用清晰、光线均匀的叶片近照</small></button>
          <div v-else class="photo"><img :key="preview" :src="preview" alt="待检测照片" @load="ready=true" @error="clearFile();warning='无法读取图像，请重新选择照片。'">
            <button v-for="(item,i) in boxes" :key="i" class="box" :class="{active:i===selected, healthy:healthy(item)}" :style="boxStyle(item.bbox, detect.data.width, detect.data.height)" :aria-label="item.disease_name" @click="select(i)"><b>{{ i+1 }}</b></button>
          </div>
        </div>
        <div class="row file" v-if="file"><small>{{ file.name }}</small><button class="link" aria-label="移除图片" @click="clearFile"><X/></button></div>
        <p v-if="warning" role="alert">{{ warning }}</p>
        <div class="row foot"><small>{{ detect.data ? `${detect.data.width} × ${detect.data.height} · ${detect.data.model}` : '原图预览 · 单张检测' }}</small><button class="primary" :disabled="!ready || detect.busy" @click="scan"><LoaderCircle v-if="detect.busy" class="spin"/><ScanLine v-else/>{{ detect.busy ? '检测中' : detect.error ? '重试检测' : detect.data ? '重新检测' : '开始检测' }}</button></div>
      </section>
      <section class="card results">
        <div class="row"><h2><ListChecks/>检测结果</h2><small class="tag">{{ detect.data ? `${boxes.length} 个目标` : detect.busy ? '检测中' : '待检测' }}</small></div>
        <div v-if="!boxes.length" class="empty" aria-live="polite"><LoaderCircle v-if="detect.busy" class="spin"/><ImagePlus v-else/>
          <strong>{{ detect.error ? '检测失败' : detect.busy ? '正在识别图像' : detect.data ? '未检测到目标' : '暂无检测结果' }}</strong>
          <p v-if="detect.error" role="alert">{{ detect.error }}</p><small v-else>{{ detect.data ? '可换个角度拍摄后再试' : '检测完成后，这里将显示类别和置信度' }}</small>
        </div>
        <template v-else>
          <small>选择目标，同步定位检测框和问答对象</small>
          <div class="list"><button v-for="(item,i) in boxes" :key="i" :aria-pressed="selected===i" @click="select(i)"><b :class="{healthy:healthy(item)}">{{ i+1 }}</b><span>{{ item.disease_name }}<small v-if="healthy(item)">健康类</small></span>{{ percent(item.confidence) }}<Check v-if="selected===i"/></button></div>
        </template>
        <p class="note"><Info/>没有检测框不代表植株健康。结果仅供参考，请结合现场情况判断。</p>
      </section>
      <section class="card">
        <h2><BookOpen/>知识问答</h2>
        <label v-if="current"><input type="checkbox" v-model="linked" @change="clearAnswer">结合检测目标：{{ current.disease_name }} · {{ percent(current.confidence) }}</label>
        <small v-else>可直接提问，无需上传图片。</small>
        <form @submit.prevent="ask(query)"><textarea v-model="query" placeholder="想了解哪些症状或养护注意事项？" rows="3"></textarea><button class="primary" :disabled="!query.trim() || advice.busy || detect.busy"><LoaderCircle v-if="advice.busy" class="spin"/><Send v-else/>{{ advice.busy ? '查询中' : '提问' }}</button></form>
        <div aria-live="polite" v-if="asked" class="answer"><strong>{{ asked }}</strong>
          <p v-if="advice.error" role="alert">{{ advice.error }} <button class="link" @click="ask(asked)">重试提问</button></p>
          <template v-if="advice.data"><p v-if="advice.data.degraded" class="note"><Info/>当前为降级回答，信息可能不完整，请核对资料。</p>
            <p class="text">{{ advice.data.advice }}</p>
            <h3>引用来源</h3><small v-if="!advice.data.sources?.length">未返回引用来源</small>
            <div class="source" v-for="s in advice.data.sources" :key="s.index">[{{ s.index }}] {{ s.doc_title }} {{ s.heading }}<a v-if="s.source?.startsWith('https://')" :href="s.source" target="_blank" rel="noopener noreferrer">{{ s.source }}</a><small v-else>{{ s.source }}</small></div>
            <h3 v-if="advice.data.reference_images?.length">参考图片</h3><div class="gallery"><a v-for="pic in advice.data.reference_images" :key="pic.image_path" :href="imageUrl(pic.image_path)" target="_blank" rel="noopener"><img :src="imageUrl(pic.image_path)" alt="参考图，点击查看原图"></a></div>
          </template>
        </div>
      </section>
      <section class="card">
        <div class="row"><h2><Images/>相似病例</h2><button class="link" :disabled="!ready || cases.busy" @click="cases.run(file)"><LoaderCircle v-if="cases.busy" class="spin"/><Search v-else/>{{ cases.busy ? '检索中' : cases.error ? '重试检索' : '以图搜索' }}</button></div>
        <p v-if="cases.error" role="alert">{{ cases.error }}</p>
        <template v-else-if="cases.data"><small>{{ cases.data.mode === 'clip' ? 'CLIP 图像检索' : '颜色与纹理检索' }} · 相似度不是诊断置信度</small><p v-if="!cases.data.image_hits.length">未找到相似病例。</p>
          <div class="gallery"><a v-for="hit in cases.data.image_hits" :key="hit.image_path" :href="imageUrl(hit.image_path)" target="_blank" rel="noopener"><img :src="imageUrl(hit.image_path)" alt="病例图，点击查看原图">{{ hit.disease_name }}<small>相似度 {{ percent(hit.similarity) }}</small></a></div>
        </template>
        <div v-else class="empty compact"><Images/><small>{{ cases.busy ? '正在查询本地图库' : '使用当前照片，查找知识库中的相似病例' }}</small></div>
      </section>
    </div>
  </main>
</template>

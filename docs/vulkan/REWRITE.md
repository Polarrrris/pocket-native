# Vulkan 渲染器重寫：以 GLES 版為底（2026-12-12）

## 原則
- 複製 engine/gpu/src/raster/gles.rs 和 gles/ 到新目錄，只把 GL 呼叫（約 550 處）換成 Vulkan。
  決策邏輯（合併繪製、畫面外剔除、頂點常駐、貼圖快取、緩衝區接管與轉格式、背景編譯、替身）照搬。
- GLES 版不動。舊 Vulkan 版（vulkan.rs，移植自 Zakuro）保留當備案；新版用開關選擇，追上後才換預設。
- 通用做法，不做單一遊戲特例。

## 已驗證
- engine/gpu/shaders/raster.frag（GLES 版的像素 shader）是 #version 450 + specialization constant，
  glslc 可直接編成 SPIR-V。不需要在執行期編 GLSL。
  要改：alpha0..2 在 binding 3..5，和 Draw/Tables 區塊撞號，Vulkan 版要換號。
- sources.rs 對它做的文字特化（展開 combiner、展開光照、半精度）改成 spec constant 或預先建好的變體。

## 階段（每階段可在掌機上看）
1. 骨架：指令執行緒與工作佇列、裝置、繪製用的緩衝區與貼圖、像素 shader、畫面輸出。目標：看得到畫面。
2. 緩衝區與搬移：adopt / reinterpret / texture_copy / display_transfer。
   用繪製流程取代 compute，畫面緩衝區不再需要 STORAGE，AFBC 才能生效。
3. 繪製：頂點常駐、硬體讀取、合併繪製、畫面外剔除。
4. 頂點 shader 翻譯、背景編譯、替身、開機預先編譯（沿用 states.rs）。
5. 掌機調校，追上 GLES 版後換成預設。

## 進度
- 2026-12-12 階段 1 開始：底層 engine/gpu/src/raster/vk2.rs（貼圖、目標、管線快取、動態狀態、繪製、讀回）完成。
  像素 shader 由 shaders/vk2/build.sh 從 GLES 版產生（只改 alpha 貼圖的 binding 為 5..7；改 raster.frag 後要重跑）。
  頂點 shader 沿用 shaders/vk/raster.vert.spv。測試：`../test.sh vk2`（VM 編譯、Deck 的 RADV 上執行）通過，未在 Mali 上跑。
- 2026-12-12 暫存器→狀態/uniform/常數（vk2/pica.rs，沿用 GLES 的 fragment_constants）完成，測試通過。
- 2026-12-12 渲染器本體第一版（vk2/renderer.rs，ZAKURO_VK2=1）裝上掌機：CPU 算頂點、CPU 做畫面傳輸、畫面經記憶體顯示。等使用者看畫面。
- 2026-12-12 階段 2 裝上掌機（adc44d6）：傳輸、貼圖複製、螢幕畫面、畫好的緩衝區當貼圖、adopt/reinterpret 都在 GPU；面板用的 GLES 不再準備遊戲 shader。等使用者看畫面與統計。
- 下一步（階段 3）：頂點在 GPU 計算（硬體讀取、頂點常駐）、合併繪製、畫面外剔除。
- vk2 待補：描述子集超過每幀 4096 個時要換幀；上傳改用獨立指令緩衝區，避免打斷繪製流程。

## Stage 3 (2026-12-12): installed, awaiting device run
- vk2/shade.rs: vertex programs translated on a thread (glsl_vk, binding 6 moved
  to 8), fetched arrays bound as vertex buffers, unchanging ones kept in a 48 MiB heap.
  CPU shades while a program translates, geometry shaders, partial tiles.
- Pipeline cache kept in $ZAKURO_DATA/vk2-pipelines.bin.
- Still to do: draw merging, offscreen culling.

## 重做（2026-12-12）：照原則做，GLES 版的程式原樣跑在 Vulkan 上
vk2 是另寫的繪圖器，沒照上面的原則；同樣的畫面顯卡時間是 GLES 版的約 3.7 倍（3D Land）。改為：
- raster/vkgl/：gles.rs、gles/ 用到的 glow 子集（約 110 個函式），以 Vulkan 實作（狀態追蹤、管線、render pass）。
- raster/vkes.rs、vkes/：gles.rs、gles/ 的複製品，`glow` 換成 vkgl，決策邏輯不改。
- shader：GLES 版的 GLSL 文字在掌機上用 glslang（靜態連結）編成 SPIR-V；loose uniform 改寫成 push constant。
- 建置：VM 映像 pocket-native-build:cxx（原映像 + g++-8 交叉編譯器），連結 libstdc++ 靜態。
- 面板輸出照 vk2：畫面讀回記憶體，由 GLES 顯示。
- 開關：ZAKURO_VKES=1。vk2 與舊版保留。
- 2026-12-12 完成並裝上掌機（4140de5，pocket-native.vkes，遊戲資料夾有 use-vkes 時由 run-vulkan.sh 啟用）。
  Deck RADV 上 ZAKURO_VKES=1 整套 GPU 測試 156/156 通過（GLES 版測試改指向 vkes 的 18 項含在內）。
  Vulkan 驗證層未跑（自動模式不允許載入下載的函式庫）。掌機上未驗證。
  與 GLES 版刻意不同：三個 compute shader 改為全螢幕繪製；螢幕畫面晚一張讀回；翻譯頂點 shader 的管線背景編譯、編好前該繪製略過。

# 計量經濟學逐章複習（econometrics_guide）

以「應用因果推論」為目標排序的計量經濟學學習網站：先補基礎，再學DID、IV、RDD與面板固定效果，最後延伸到財務工具與結構估計。

網站：https://wertyjjj.github.io/econometrics_guide/

## 內容

- **導覽**：學習路線、與《Mostly Harmless Econometrics》、《Causal Inference: The Mixtape》的章節對照
- **① 基礎**：描述統計、簡單與多元迴歸、標準誤、大樣本理論
- **② 因果思維**：識別、因果圖、後門與遺漏變數偏誤、處理效果
- **③ 核心工具**：固定效果、DID、事件研究、工具變數、斷點迴歸、logit/probit
- **④ 財務**：Fama-MacBeth、投資組合排序、因子模型
- **⑤ 依題目補充**：多重檢定與回測過度擬合、模擬、Double ML、配對、部分識別
- **⑥ 結構估計**：MLE、假設檢定理論、GMM、拍賣估計、QRE

每章包含原書重點、圖解（依概念自行繪製的示意圖）、例子故事（以自己的話重述原書例子）、算算看（帶入數字逐步計算）、模擬試題、動手寫Code、補充基礎、讀論文時的要點與自我檢測。章節內容依Nick Huntington-Klein《The Effect》（https://theeffectbook.net/ ）各章小節以中文改寫整理。

## 另外的頁面

- **論文拆解實戰**：讀論文的五個問題，以及可填寫的「偏誤—解法對照表」
- **數學練習題庫**：加總、期望值與變異數、對數、微分與最適化、矩陣、機率，共100題（不重複各章試題）

## 程式練習

`labs/` 資料夾是網站「動手寫Code」的完整Python程式，皆用模擬資料，可直接執行：

```
pip install numpy pandas statsmodels linearmodels scipy
python labs/l8.py
```

## 進度儲存

每章底部可勾選完成並寫筆記；試題作答與論文對照表也會一起儲存。資料存在瀏覽器的localStorage（只保存在該裝置的該瀏覽器）。

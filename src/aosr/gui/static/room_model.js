// 自訂房間頁（#1315）：上傳 → 檢查與圖層 → 每層選吸音 → 背景算低頻，輪詢到結果畫曲線。
(() => {
  const $ = (id) => document.getElementById(id);
  const TICKS_HZ = [20, 30, 40, 50, 60, 80, 100, 150, 200, 300];
  // 顏色從外框的色票讀（app.css），深底上分得開；讀不到才用後面的備用色。
  const css = (name, fallback) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
  const COLORS = [css("--c1", "#6fa8dc"), css("--c2", "#ef8a2e"), css("--c3", "#8fbf7f"), css("--c4", "#b39ddb")];
  // starting：還在等回覆的那一次「算低頻」的記號（沒有就是 null），stopPolling 會清掉。
  let model = null, timer = null, plot = null, activeRun = null, upload = 0, starting = null;
  // 每份模型各自記著選好的材料（逐塊審主線第五步 Astra 5-03：修前換檔失敗或選回同一檔，每一層都重設成硬牆）。
  const drafts = new Map();
  // 檔名 → 那個檔名上一次讀成的模型代號：在 Rhino 改完存回同一個檔名再傳，內容變了代號跟著變，同名圖層選好的材料
  // 照上一版帶過去、說一句（逐塊審主線第五步 Fable F-L3：修前全回硬牆）。
  const lastOf = new Map();

  async function call(url, body) {
    const response = await fetch(url, body === undefined ? {} :
      {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
    // 回的不是 JSON（代理的錯誤頁、純文字 500）就說 HTTP 狀態，不讓 JSON 解析的英文錯誤蓋掉（逐塊審主線第五步 agy 筆記-1）。
    // 讀到一半斷線（TypeError）照舊丟出去，輪詢靠它分辨「連不上」。
    const data = await response.json().catch((error) => { if (error instanceof SyntaxError) return null; throw error; });
    if (!response.ok || data === null) throw Object.assign(new Error(data?.error || `伺服器回 ${response.status}，回覆讀不懂`),
      {materialsChanged: data?.materials_changed === true});
    return data;
  }

  function base64(buffer) {
    const bytes = new Uint8Array(buffer);
    let text = "";
    for (let i = 0; i < bytes.length; i += 0x8000) text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
    return btoa(text);
  }

  // 螢幕上此刻每一層選的材料（圖層名 → 材料代號）。
  const picked = () => Object.fromEntries([...document.querySelectorAll("#layers select")]
    .map((select) => [select.dataset.layer, select.value]));

  // 這一層每一種面都用得上的材料（伺服器同一把擋；Astra 5-04：只鋪地板的不列在天花那一層；地板天花畫在同一層的要兩種都能用）。
  // 造型層不限。帶材料時也用這一把核對上一版選的那一筆還用不用得上。
  const usable = (data, layer) => data.choices.filter((choice) => !layer.faces || !choice.faces ||
    layer.faces.every((face) => choice.faces.includes(face)));

  // 低頻、高音共用；等選單時換房或改材料，就丟掉這次回覆。
  async function refreshMaterials(isCurrent, stateId) {
    const data = await call("/api/room-model-materials");
    if (!isCurrent()) return;
    drafts.set(model.id, picked());
    stopPolling();
    showModel({...model, choices: data.choices});
    document.dispatchEvent(new CustomEvent("room-model-materials"));
    $(stateId).textContent = "材料已更新，請確認後再算";
  }
  window.roomModelMaterials = Object.freeze({refresh: refreshMaterials});

  function showModel(data) {
    const changed = model?.id !== data.id;
    model = data;
    Object.assign($("model").dataset, {id: data.id, ok: String(data.ok)});  // 高音那一支（room_model_high.js）讀這兩格
    $("model").hidden = false;
    $("result").hidden = true;
    $("problems").replaceChildren(...data.problems.map((p) => {
      const item = document.createElement("li");
      item.textContent = p.text;
      if (p.blocking) item.className = "notice";
      return item;
    }));
    $("layers").replaceChildren(...data.layers.map((layer) => {
      const row = document.createElement("tr");
      const name = document.createElement("td"), area = document.createElement("td"), pick = document.createElement("td");
      const swatch = document.createElement("span");
      swatch.className = "swatch"; swatch.style.background = layer.color;
      name.append(swatch, layer.name);
      area.textContent = layer.area_m2 === null ? "—" : layer.area_m2.toFixed(2);  // 算不出來（NaN 頂點）時伺服器給 null
      const select = document.createElement("select");
      select.dataset.layer = layer.name;
      const groups = new Map();
      usable(data, layer).forEach((choice) => {
        // 每一筆帶著頁面當初看到的版本；開算時送回去核，別的分頁改過同一筆就由伺服器擋下來（逐塊審主線第五步 Astra 5-05）。
        const option = new Option(choice.label, choice.key);
        if (choice.version) option.dataset.version = choice.version;
        if (!choice.group) { select.add(option); return; }
        if (!groups.has(choice.group)) {
          const group = document.createElement("optgroup");
          group.label = choice.group;
          groups.set(choice.group, group);
          select.append(group);
        }
        groups.get(choice.group).append(option);
      });
      const kept = drafts.get(data.id)?.[layer.name];
      if (kept !== undefined && [...select.options].some((option) => option.value === kept)) select.value = kept;
      pick.append(select);
      row.append(name, area, pick);
      return row;
    }));
    if (changed) document.dispatchEvent(new CustomEvent("room-model-shown"));  // 高音那一支換房才放掉舊結果
    $("preview").innerHTML = data.preview_svg;
    // 01 的「自訂」（room_shape.js）另有平面、側面兩張，圖底下那一行寫外框長寬高；/room-model 那一頁沒有這兩格。
    if ($("rm-plan")) $("rm-plan").innerHTML = data.plan_svg || "";
    if ($("rm-side")) $("rm-side").innerHTML = data.side_svg || "";
    $("model").dataset.size = data.size_m ? data.size_m.join(" × ") : "";
    // 貼齊外殼的造型低頻切不了網格：只鎖低頻鈕、講原因，高音照算（逐塊審主線第五步 Astra 5-11）。
    $("run").disabled = !data.ok || Boolean(data.low_problem);
    $("state").textContent = data.ok ? (data.low_problem || "") : "沒過檢查，不能算";
    document.dispatchEvent(new CustomEvent("room-model-loaded"));
  }

  const AXIS = () => ({stroke: css("--soft", "#a0a7ad"), grid: {stroke: css("--line", "#363b40"), width: 1},
                      ticks: {stroke: css("--line", "#363b40"), width: 1}});

  function draw(result) {
    $("result").hidden = false;
    if (plot) plot.destroy();
    const target = $("chart");
    plot = new uPlot({width: target.clientWidth || 900, height: 380, legend: {live: false},
      scales: {x: {time: false, distr: 3, range: (u, min, max) => [min, max]}},
      axes: [{label: "頻率（Hz）", splits: (u) => TICKS_HZ.filter((f) => f >= u.scales.x.min && f <= u.scales.x.max),
              filter: (u, splits) => splits, ...AXIS()},
             {label: "聲壓級（dB）", ...AXIS()}],
      series: [{}, ...result.curves.map((curve, i) => ({label: curve.label, stroke: COLORS[i % COLORS.length], width: 1.5}))]},
      [result.frequencies_hz, ...result.curves.map((curve) => curve.spl_db)], target);
    $("modes").textContent = "模態（Hz）：" + result.modes_hz.map((f) => f.toFixed(1)).join("、");
    $("mesh").innerHTML = result.mesh_svg;
    $("facts").textContent = `網格 ${result.mesh.tetrahedra} 個四面體，空氣 ${result.mesh.volume_m3} m³，算了 ${result.seconds} 秒`;
  }

  // 視窗改大小、或 01 從長方形換回自訂（room_shape.js 發 resize）：曲線照現在的寬重排，藏著時畫的不會卡在 900 像素寬。
  window.addEventListener("resize", () => {
    const width = $("chart").clientWidth;
    if (plot && width) plot.setSize({width, height: 380});
  });

  // 放掉這一份低頻工作：在輪詢的不再問，還在等起算回覆的那一次也不接（換房、改材料、重按都走這裡）。
  function stopPolling() {
    clearTimeout(timer); timer = null; activeRun = null; starting = null;
  }

  // 問完一次才排下一次；activeRun 是這一跑的記號（不是工作代號），同一個工作重按過，舊的那一串也對不上
  // （逐塊審主線第五步 agy R2-02：修前每三秒照發、不等上一次，被超車的舊一次斷線也停掉整個輪詢、解鎖報錯）。
  const later = (run) => { timer = setTimeout(() => poll(run), 3000); };

  async function poll(run) {
    try {
      // 連不上（fetch 本身失敗，瀏覽器丟 TypeError）不是工作失敗：後端照算，等一下再問。伺服器回的錯照舊停。
      const data = await call(`/api/room-model-jobs/${run.id}`).catch((error) => {
        if (error instanceof TypeError) return null;
        throw error;
      });
      if (run !== activeRun) return;  // 換了房或重按過：舊工作的回應不畫、不動計時器
      if (data === null) { $("state").textContent = "連不上伺服器，等一下再問"; later(run); return; }
      $("state").textContent = data.status === "done" ? "" : data.text + (data.error ? "\n" + data.error : "");
      if (data.status === "running") { later(run); return; }
      stopPolling();
      $("run").disabled = false;
      // 畫圖拋錯在這裡接住、說一句：上面已停輪詢，丟到下面的 catch 會被當成過期回覆吞掉，畫面空白沒原因（逐塊審主線第五步 Astra 5-17）。
      if (data.result) {
        try { draw(data.result); } catch (error) { $("result").hidden = true; $("state").textContent = "畫圖失敗：" + error.message; }
      }
    } catch (error) {
      if (run !== activeRun) return;
      stopPolling();
      $("run").disabled = false;
      $("state").textContent = error.message;
    }
  }

  // 「長方形」回 01：網址帶著方案（01 按「自訂」時帶上開著的那一份，app_shell.js）就回那一份，頂列 01／03 也照它
  // （逐塊審主線第五步 Astra 5-02：修前頂列「03」開最近存的別份）；沒帶才看從哪一頁來的。
  // 01 上（room_shape.js）沒有這一顆連結：「長方形」就在同一頁。
  const own = new URLSearchParams(location.search).get("scheme");
  if ($("shape-box")) {
    if (own) $("shape-box").href = "/?scheme=" + encodeURIComponent(own);
    else try {
      const from = new URL(document.referrer);
      if (from.origin === location.origin && from.pathname === "/") $("shape-box").href = from.pathname + from.search;
    } catch { /* 沒有來源頁（直接打網址）：照舊回 / */ }
  }

  // 改了任何一層的材料：記進這份模型的草稿，還在算或已畫的低頻結果是上一組材料的，放掉、說一句
  // （逐塊審主線第五步 Astra 5-01：修前選單顯示新的、曲線是舊的）。高音那一支聽同一個事件。
  $("layers").addEventListener("change", (event) => {
    const select = event.target.closest?.("select[data-layer]");
    if (!select || !model) return;
    drafts.set(model.id, {...drafts.get(model.id), [select.dataset.layer]: select.value});
    // 起算的請求還在路上也算（Fable F-L2：修前那一跑回來默默作廢，畫面不說一句）。
    const had = activeRun !== null || starting !== null || !$("result").hidden;
    stopPolling();
    $("result").hidden = true;
    $("run").disabled = !model.ok || Boolean(model.low_problem);
    if (had) $("state").textContent = "材料改了，按「算低頻」重新算";
    document.dispatchEvent(new CustomEvent("room-model-materials"));
  });

  $("file").addEventListener("change", async () => {
    const file = $("file").files[0];
    if (!file) return;
    // 較早的上傳回應對不上就不畫。舊房（選好的材料、結果）等新檔讀成功才換掉：讀不成照舊留著（Astra 5-03）。
    const mine = ++upload;
    $("state").textContent = "讀取中…";
    try {
      const buffer = await file.arrayBuffer();
      // 讀完就清掉選檔格：在 Rhino 改完存回同一個檔名再選一次，瀏覽器才會再通知（agy R2-01：修前選同一檔沒反應，
      // 照舊模型算）。程式清掉不會再觸發 change。
      $("file").value = "";
      const data = await call("/api/room-models", {file_name: file.name, data_base64: base64(buffer)});
      if (mine !== upload) return;
      $("file-name").textContent = file.name;
      const before = lastOf.get(file.name), was = before === undefined ? undefined : drafts.get(before);
      // 帶材料：逐層核對上一版選的那一筆在這一份還用不用得上；帶得成的才帶，帶不成的分開記下來、點名圖層與原因
      // （sol 審查 2：修前只核圖層同名，材料被刪或面別改了仍宣稱帶過來，該層其實以硬牆開算）。
      const kept = Object.create(null), lost = [];
      if (before !== data.id && !drafts.has(data.id) && was !== undefined) {
        for (const layer of data.layers) {
          if (!Object.hasOwn(was, layer.name)) continue;
          if (usable(data, layer).some((choice) => choice.key === was[layer.name])) kept[layer.name] = was[layer.name];
          else lost.push(`${layer.name}（${data.choices.some((choice) => choice.key === was[layer.name]) ? "這一層的面用不上" : "材料已不存在"}）`);
        }
      }
      const carried = Object.keys(kept).length > 0;
      if (carried) drafts.set(data.id, {...kept});
      lastOf.set(file.name, data.id);
      // 同一份內容（代號沒變）換檔名重傳、又要把材料帶過來：螢幕上此刻每一層選的材料先記下，帶完核對實際有沒有變
      // （sol 審查 1：修前帶過來的材料換掉了選單，畫面上與還在算的卻還是舊材料的結果）。
      const shown = model?.id === data.id ? picked() : null;
      if (model?.id !== data.id) {
        stopPolling();
        $("result").hidden = true;
      }
      showModel(data);
      const turned = shown !== null && Object.entries(picked()).some(([layer, key]) => shown[layer] !== key);
      // 實際材料改了：低頻與高音的起算、輪詢與結果都是上一組材料的，一起放掉；高音那一支聽同一個事件。
      if (turned) {
        stopPolling();
        $("result").hidden = true;
        $("run").disabled = !data.ok || Boolean(data.low_problem);
        document.dispatchEvent(new CustomEvent("room-model-materials"));
      }
      const notes = [];
      if (carried) notes.push("同名圖層選好的材料照上一版帶過來");
      if (lost.length) notes.push(`帶不過來：${lost.join("、")}，這幾層回到硬牆`);
      if (turned) notes.push("材料改了，按「算低頻」重新算");
      if (data.ok && notes.length) $("state").textContent = `「${file.name}」改過了：${notes.join("；")}，請再核對`;
    } catch (error) {
      if (mine !== upload) return;
      $("file").value = "";
      $("state").textContent = `「${file.name}」沒讀成：${error.message}` + (model ? "；畫面上還是原來那一份" : "");
    }
  });

  $("run").addEventListener("click", async () => {
    const materials = Object.create(null);  // 圖層名剛好叫 __proto__ 也照樣送
    const versions = Object.create(null);  // 頁面當初看到的材料版本（Astra 5-05）
    document.querySelectorAll("#layers select").forEach((select) => {
      materials[select.dataset.layer] = select.value;
      const version = select.selectedOptions[0]?.dataset.version;
      if (version) versions[select.dataset.layer] = version;
    });
    $("run").disabled = true;
    $("result").hidden = true;  // 這一跑算的是現在這一組材料：上一組的曲線先拿掉，重算失敗也不留著（Astra 5-01）
    // 等回覆時換了房、改了材料（stopPolling 清掉記號）或又按了一次（換了記號），這一次的回覆成功失敗都不接
    // （逐塊審主線第五步 Astra 5-08②：修前起算失敗晚到，把已換上、沒過檢查那一份的低頻鈕解鎖，蓋掉「沒過檢查」）。
    const mine = starting = {};
    try {
      const job = await call(`/api/room-models/${model.id}/runs`, {materials, versions});
      if (starting !== mine) return;
      $("state").textContent = job.display_text || "計算低頻中";
      stopPolling();
      activeRun = {id: job.run_id};
      later(activeRun);
    } catch (error) {
      if (starting !== mine) return;
      if (error.materialsChanged) {
        try { await refreshMaterials(() => starting === mine, "state"); }
        catch (refreshError) {
          if (starting === mine) $("state").textContent = `材料選單更新失敗：${refreshError.message}；請重新上傳模型再選材料`;
        }
        if (starting !== mine) return;
      } else $("state").textContent = error.message;
      starting = null;
      $("run").disabled = false;
    }
  });
})();

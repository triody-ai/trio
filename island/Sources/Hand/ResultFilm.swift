import Foundation
import Sessions

/// The first frame is available as soon as the result is opened, including offline.
public enum ResultFilm {
    static func isWeather(_ row: Row) -> Bool {
        let title = row.name.lowercased()
        return ["天气", "气温", "降雨", "weather", "forecast"].contains(where: title.contains)
    }

    public static func page(for row: Row) -> String {
        func escape(_ text: String) -> String {
            text.replacingOccurrences(of: "&", with: "&amp;")
                .replacingOccurrences(of: "<", with: "&lt;")
                .replacingOccurrences(of: ">", with: "&gt;")
        }
        let result = row.said ?? ""
        let rain = result.contains("雨") || result.localizedCaseInsensitiveContains("rain")
        let excerpt = result.split(whereSeparator: \.isNewline).last.map(String.init) ?? result
        let weather = isWeather(row)
        let report = result.components(separatedBy: CharacterSet(charactersIn: "，。；\n"))
        let details = report.filter { line in
            line.count <= 35 && line.range(of: #"[0-9].*(?:雨|冷|温|℃|°|mm|晴)"#, options: .regularExpression) != nil
        }.prefix(3)
        let findings = weather ? details.map { "<span>" + escape($0) + "</span>" }.joined() : ""
        return """
        <!doctype html><html><head><meta charset="utf-8"><meta name="color-scheme" content="dark">
        <style>
        *{box-sizing:border-box}body{margin:0;color:#f1ebe0;background:#101011;font:16px -apple-system,sans-serif;overflow:hidden}
        main{height:100vh;padding:40px;display:flex;flex-direction:column;background:radial-gradient(ellipse at 58% 34%,#322323,transparent 61%)}
        header{display:flex;align-items:center;gap:9px;color:#d6cfc3;font-weight:600}i{width:13px;height:13px;border:2px dotted #fa7957;border-radius:50%}
        small{margin-left:auto;font:11px ui-monospace,monospace;color:#afa298}
        aside{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0 4px}aside:empty{display:none}aside span{border-bottom:1px solid #a76b58;padding:5px 0;color:#edbba6;font-size:14px}canvas{width:100%;flex:1;min-height:0}section{border-top:1px solid #58403b;padding-top:22px;animation:rise 1s ease-out both}
        h1{margin:0 0 14px;font-size:33px;letter-spacing:-.04em;line-height:1.15}
        p{margin:0;color:#c4bab0;line-height:1.55;display:-webkit-box;-webkit-line-clamp:5;-webkit-box-orient:vertical;overflow:hidden}
        @keyframes rise{from{opacity:0;transform:translateY(12px)}}
        @media(prefers-reduced-motion:reduce){section{animation:none}}
        </style></head><body><main><header><i></i>taco<small>\(escape((row.cwd as NSString).lastPathComponent))</small></header>
        <canvas aria-hidden="true"></canvas><section><h1>\(escape(row.name))</h1><aside>\(findings)</aside><p>\(escape(excerpt))</p></section></main>
        <script>
        const canvas=document.querySelector('canvas'),ctx=canvas.getContext('2d'),rain=\(rain);
        const start=performance.now(),still=matchMedia('(prefers-reduced-motion: reduce)').matches;
        function frame(now){
          const w=canvas.clientWidth,h=canvas.clientHeight,r=Math.min(w,h)*.31;
          const scale=Math.min(devicePixelRatio,2);
          if(canvas.width!==Math.round(w*scale)||canvas.height!==Math.round(h*scale)){
            canvas.width=Math.round(w*scale);canvas.height=Math.round(h*scale);
          }
          ctx.setTransform(scale,0,0,scale,0,0);ctx.clearRect(0,0,w,h);
          const t=still?8:Math.min(10,(now-start)/1000);
          if(\(weather)){
            ctx.save();ctx.translate(w*.5,h*.48);
            // Multiple contour lines give the cloud a topographic cross-section.
            for(let i=24;i>=0;i--){
              const depth=i/24,x=depth*8+Math.sin(t*.45)*4,y=depth*16;
              ctx.save();ctx.translate(x,y);ctx.scale(r/100,r/100);
              ctx.beginPath();ctx.moveTo(-99,29);ctx.bezierCurveTo(-136,26,-133,-23,-99,-29);
              ctx.bezierCurveTo(-96,-66,-57,-84,-24,-65);ctx.bezierCurveTo(9,-115,82,-84,81,-39);
              ctx.bezierCurveTo(136,-42,148,22,105,30);ctx.closePath();
              ctx.fillStyle=i===0?'#292329':'#17171a';ctx.fill();
              ctx.strokeStyle='rgba(255,161,126,'+(.15+.45*(1-depth))+')';ctx.stroke();ctx.restore();
            }
            ctx.restore();
          }else{
          ctx.save();ctx.translate(w*.5,h*.51);ctx.rotate(-.22);
          for(let ring=0;ring<26;ring++){
            const lat=(ring/25-.5)*Math.PI;
            for(let j=0;j<92;j++){
              const a=j*Math.PI/46+t*.18;
              const x=Math.cos(lat)*Math.cos(a),z=Math.cos(lat)*Math.sin(a);
              const y=Math.sin(lat)*.92-z*.28;
              ctx.fillStyle='rgba(255,'+(145+Math.round(42*z))+',117,'+(.13+.68*(z+1)/2)+')';
              ctx.fillRect(x*r,y*r,z>0?1.8:1.1,z>0?1.8:1.1);
            }
          }
          ctx.strokeStyle='#cf795c';ctx.lineWidth=.7;ctx.beginPath();ctx.ellipse(0,0,r*1.55,r*.27,-.12,0,Math.PI*2);ctx.stroke();ctx.restore();}
          if(rain){ctx.strokeStyle='rgba(189,201,214,.36)';ctx.beginPath();
            for(let j=0;j<78;j++){const x=w*.17+(j*73)%(w*.66),y=h*.62+(j*41+t*(33+j%9))%(h*.35);ctx.moveTo(x,y);ctx.lineTo(x-3,y+9)}ctx.stroke()}
          if(!still&&t<10)requestAnimationFrame(frame);
        }
        requestAnimationFrame(frame);
        </script></body></html>
        """
    }
}

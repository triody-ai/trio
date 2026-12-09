import Foundation
import Sessions

/// The first frame is available as soon as the result is opened, including offline.
enum ResultFilm {
    static func page(for row: Row) -> String {
        func escape(_ text: String) -> String {
            text.replacingOccurrences(of: "&", with: "&amp;")
                .replacingOccurrences(of: "<", with: "&lt;")
                .replacingOccurrences(of: ">", with: "&gt;")
        }
        let result = row.said ?? ""
        let rain = result.contains("雨") || result.localizedCaseInsensitiveContains("rain")
        let excerpt = result.split(whereSeparator: \.isNewline).last.map(String.init) ?? result
        return """
        <!doctype html><html><head><meta charset="utf-8"><meta name="color-scheme" content="dark">
        <style>
        *{box-sizing:border-box}body{margin:0;color:#f1ebe0;background:#101011;font:16px -apple-system,sans-serif;overflow:hidden}
        main{height:100vh;padding:40px;display:flex;flex-direction:column;background:radial-gradient(ellipse at 58% 34%,#322323,transparent 61%)}
        header{display:flex;align-items:center;gap:9px;color:#d6cfc3;font-weight:600}i{width:13px;height:13px;border:2px dotted #fa7957;border-radius:50%}
        small{margin-left:auto;font:11px ui-monospace,monospace;color:#afa298}
        canvas{width:100%;flex:1;min-height:0}section{border-top:1px solid #58403b;padding-top:22px;animation:rise 1s ease-out both}
        h1{margin:0 0 14px;font-size:33px;letter-spacing:-.04em;line-height:1.15}
        p{margin:0;color:#c4bab0;line-height:1.55;display:-webkit-box;-webkit-line-clamp:5;-webkit-box-orient:vertical;overflow:hidden}
        @keyframes rise{from{opacity:0;transform:translateY(12px)}}
        @media(prefers-reduced-motion:reduce){section{animation:none}}
        </style></head><body><main><header><i></i>taco<small>\(escape((row.cwd as NSString).lastPathComponent))</small></header>
        <canvas aria-hidden="true"></canvas><section><h1>\(escape(row.name))</h1><p>\(escape(excerpt))</p></section></main>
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
          ctx.strokeStyle='#cf795c';ctx.lineWidth=.7;ctx.beginPath();ctx.ellipse(0,0,r*1.55,r*.27,-.12,0,Math.PI*2);ctx.stroke();ctx.restore();
          if(rain){ctx.strokeStyle='rgba(189,201,214,.36)';ctx.beginPath();
            for(let j=0;j<78;j++){const x=(j*73)%w,y=(j*41+t*(33+j%9))%h;ctx.moveTo(x,y);ctx.lineTo(x-3,y+9)}ctx.stroke()}
          if(!still&&t<10)requestAnimationFrame(frame);
        }
        requestAnimationFrame(frame);
        </script></body></html>
        """
    }
}

(function(){
 "use strict";
 var $=function(i){return document.getElementById(i)},Z={"80":1.2815515655,"90":1.6448536270,"95":1.9599639845,"99":2.5758293035};
 function normal(){var u=1-Math.random(),v=Math.random();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v)}
 function best(m){var b=0;for(var i=0;i<m;i++){var x=normal();if(Math.abs(x)>Math.abs(b))b=x}return b}
 function run(){
  var m=+$("m").value,l=$("l").value,z=Z[l],R=4000,hit=0,d=[];
  for(var r=0;r<R;r++){var b=best(m);if(Math.abs(b)<=z)hit++;if(r<60)d.push(b)}
  var share=hit/R,exact=Math.pow(l/100,m),s=function(v){return (100*v).toFixed(1)};
  $("mo").textContent=m;
  $("res").innerHTML="Simulated coverage: <b>"+s(share)+" per cent</b> of 4,000 repetitions. Proposition 12.1 gives <b>"+s(exact)+" per cent</b>. The label on the interval says "+l+".";
  var W=720,H=300,X=function(i){return 10+i*(W-20)/59},Y=function(v){return H/2-v*H/14},o='<line x1="0" x2="'+W+'" y1="'+H/2+'" y2="'+H/2+'" stroke="#231f20" stroke-width="1"/>',miss=0;
  d.forEach(function(b,i){var ok=Math.abs(b)<=z;if(!ok)miss++;o+='<line x1="'+X(i)+'" x2="'+X(i)+'" y1="'+Y(b-z)+'" y2="'+Y(b+z)+'" stroke="'+(ok?"#1f5f5a":"#b5502f")+'" stroke-width="'+(ok?2:4)+'"/><circle cx="'+X(i)+'" cy="'+Y(b)+'" r="3.4" fill="'+(ok?"#1f5f5a":"#fff")+'" stroke="'+(ok?"#1f5f5a":"#b5502f")+'" stroke-width="2"/>'});
  $("iv").innerHTML="<title>First 60 reported intervals; "+miss+" of them miss zero</title>"+o;
  $("cap").textContent="The first 60 reported intervals. The horizontal line is the true value, zero. "+miss+" of the 60 miss it: thick lines with open circles.";
 }
 $("go").addEventListener("click",run);$("m").addEventListener("input",run);$("l").addEventListener("change",run);run();
})();

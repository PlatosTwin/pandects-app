import { useEffect, useState, type CSSProperties } from "react";
import { useMediaQuery } from "@/hooks/use-media-query";
import { readLocalStorage, writeLocalStorage } from "@/lib/storage";
import "./AboutBamboo.css";

const seenKey = "pandects.about.bamboo";
const desktop = "(min-width: 1024px) and (hover: hover) and (pointer: fine)";

export function AboutBamboo() {
  const isDesktop = useMediaQuery(desktop);
  return isDesktop ? <FirstVisit /> : null;
}

function FirstVisit() {
  const [show, setShow] = useState(false);

  useEffect(() => {
    if (readLocalStorage(seenKey)) return;

    let cancelled = false;
    const reveal = () => {
      if (cancelled || readLocalStorage(seenKey)) return;
      writeLocalStorage(seenKey, "1");
      // Skip the egg if the browser cannot remember it.
      if (readLocalStorage(seenKey) === "1") setShow(true);
    };

    const frame = requestAnimationFrame(() => {
      // Two newly opened About tabs can reach the first paint together.
      if (navigator.locks) {
        void navigator.locks.request(seenKey, reveal).catch(reveal);
      } else {
        reveal();
      }
    });
    return () => {
      cancelled = true;
      cancelAnimationFrame(frame);
    };
  }, []);

  return show ? <Bamboo /> : null;
}

function timing(start: number, duration: number) {
  return { "--start": `${start}ms`, "--duration": `${duration}ms` } as CSSProperties;
}

type Brushstroke = {
  from: [number, number];
  to: [number, number];
  width: number;
  start: number;
};

// Draw in local coordinates so every wash follows its own brush direction.
function brush({ from: [x, y], to: [u, v], width }: Brushstroke) {
  const angle = Math.atan2(v - y, u - x) * 180 / Math.PI;
  return `translate(${x} ${y}) rotate(${angle}) scale(${Math.hypot(u - x, v - y) / 100} ${width / 16})`;
}

function Cane(props: Brushstroke) {
  return (
    <g transform={brush(props)} style={timing(props.start, 340)}>
      <path className="trace" pathLength="1" strokeWidth="1.15"
        d="M0-8.1 Q23-6.9 46-7.2 L82-7.7 Q95-8 97-9" />
      <path className="trace" pathLength="1" strokeWidth=".8"
        d="M2 8 Q24 6 77 6.8 L96 8" />
      <g className="wash">
        <path fill="url(#bamboo-cane)" d="M0-8 Q53-6 97-9 Q94-3 97 8 Q51 5 0 8 Q3 0 0-8" />
        <path opacity=".46" d="M3-7.9L39-7 12-6 70-6.6 6-5ZM55-6L96-8.4 95-5 89-6ZM1 5Q25 4 59 5L8 6.8Z" />
        <path className="paper" opacity=".52" d="M5-3L45-3.6 26-3 87-4 31-2.6ZM18 1.5L95 0 85 1 93 1.2 58 1.4 49 2ZM52 2L89 2.4 80 3Z" />
        <path opacity=".36" d="M9-4L49-5 25-4ZM51 3L96 3 95 4ZM33 6L96 5.4 95 7Z" />
      </g>
      <g className="joint">
        <path d="M96-8Q100-4 98 5L96 9 99 11Q102 6 101-4L100-9 97-10Z" />
        <path d="M96-7Q99-11 106-13L100-9 104-8 98-7M98 7Q103 9 105 13L100 10 94 11Z" />
        <path className="paper" opacity=".76" d="M97-7Q100-1 97 7Q98 1 97-7" />
      </g>
    </g>
  );
}

function Twig({ d, start, width = 1.5 }: { d: string; start: number; width?: number }) {
  return <path className="trace" pathLength="1" style={timing(start, 260)} d={d} strokeWidth={width} />;
}

// A negative width turns the same brush over for the opposite curve.
function Leaf(props: Brushstroke & { tone?: number; slender?: boolean }) {
  const edge = props.slender
    ? "M0 0C25-9 46-13 65-8L100 0"
    : "M0 0Q24-17 41-15Q61-17 100 0";
  const blade = props.slender
    ? "Q74-2 57 1C26 6 20-1 0 0"
    : "C76-5 66-2 48-1Q18 2 12-1Z";
  return (
    <g transform={brush(props)} style={timing(props.start, 210)} opacity={props.tone}>
      <path className="trace" pathLength="1" strokeWidth=".9" d={edge} />
      <g className="wash">
        <path fill="var(--leaf)" d={edge + blade} />
        <path opacity=".42" d="M2 0Q18-5 24-6L16-3Q44-12 69-6Q39-9 29-5L41-6Z" />
        <path className="paper" opacity=".42" d="M9-2Q39-13 77-5Q45-10 17-3ZM28-2L63-5 41-2Z" />
        <path opacity=".62" d="M30-1L71-4Q56-1 30-1M58-9Q78-8 100-.3L80-6Z" />
      </g>
    </g>
  );
}

function Bamboo() {
  return (
    <div className="about-bamboo" aria-hidden="true">
      <svg viewBox="0 0 244 400" preserveAspectRatio="none" focusable="false">
        <defs>
          <linearGradient id="bamboo-cane" x2="0" y2="1">
            <stop stopColor="currentColor" />
            <stop offset=".26" stopColor="var(--jade)" />
            <stop offset=".66" stopColor="var(--jade)" stopOpacity=".44" />
            <stop offset=".9" stopColor="var(--jade)" stopOpacity=".65" />
            <stop offset="1" stopColor="currentColor" stopOpacity=".8" />
          </linearGradient>
          <linearGradient id="bamboo-leaf" x2=".9" y2=".3">
            <stop stopColor="currentColor" />
            <stop offset=".64" stopColor="var(--jade)" stopOpacity=".84" />
            <stop offset="1" stopColor="currentColor" />
          </linearGradient>
          <linearGradient id="bamboo-shoot" className="shoot" x2=".8" y2=".4">
            <stop stopColor="currentColor" />
            <stop offset="1" stopColor="var(--jade)" />
          </linearGradient>
          <filter id="bamboo-ink" colorInterpolationFilters="sRGB">
            <feTurbulence type="fractalNoise" baseFrequency=".51" numOctaves="2" result="grain" />
            <feDisplacementMap in="SourceGraphic" in2="grain" scale="1.65" xChannelSelector="R" yChannelSelector="G" />
          </filter>
        </defs>
        <g filter="url(#bamboo-ink)">
          <g opacity=".32">
            <Cane from={[-33, 393]} to={[18, 318]} width={10} start={360} />
            <Cane from={[18, 318]} to={[66, 246]} width={9} start={720} />
            <Cane from={[66, 246]} to={[105, 182]} width={7} start={1110} />
            <Twig d="M104 182l17-17 18-4 19 3" start={1460} />
            <Twig d="M105 181l6-23 9-10" start={1490} width={1} />
            <Leaf from={[112, 158]} to={[118, 115]} width={7} start={1570} />
            <Leaf from={[121, 165]} to={[153, 127]} width={-9} start={1650} slender />
            <Leaf from={[129, 164]} to={[143, 230]} width={-12} start={1770} />
            <Leaf from={[138, 162]} to={[200, 182]} width={11} start={1820} slender />
            <Leaf from={[153, 164]} to={[192, 212]} width={14} start={1910} slender />
          </g>

          <Cane from={[21, 410]} to={[44, 309]} width={19} start={150} />
          <Cane from={[44, 309]} to={[61, 216]} width={16} start={620} />
          <Twig d="M43 309Q36 290 20 284L-3 277" start={630} width={2} />
          <Leaf from={[23, 285]} to={[-8, 235]} width={-11} start={820} slender />
          <Leaf from={[18, 284]} to={[-4, 343]} width={13} start={910} tone={.72} />

          <Twig d="M46 310L64 304 85 287 111 276" start={870} width={2.6} />
          <Twig d="M81 291L97 276 102 261 119 239" start={990} />
          <Twig d="M107 277L130 267 157 264 181 267 196 273" start={1090} />
          <Twig d="M130 267L148 254 166 251" start={1170} width={1} />
          <Twig d="M89 286L108 288 121 300 130 318" start={1210} width={1.2} />
          <Twig d="M89 286l-4-11-8-9M65 303l2-8 4-6" start={1180} width={0.9} />
          <Leaf from={[99, 270]} to={[90, 207]} width={14} start={1140} tone={.75} />
          <Leaf from={[104, 257]} to={[128, 213]} width={-11} start={1280} />
          <Leaf from={[110, 277]} to={[183, 231]} width={13} start={1360} slender tone={.68} />
          <Leaf from={[147, 255]} to={[218, 253]} width={10} start={1480} />
          <Leaf from={[173, 266]} to={[232, 299]} width={9} start={1600} slender tone={.7} />
          <Leaf from={[151, 265]} to={[178, 348]} width={19} start={1710} />
          <Leaf from={[155, 266]} to={[212, 328]} width={11} start={1820} slender tone={.82} />
          <Leaf from={[121, 299]} to={[137, 385]} width={-14} start={1910} slender />
          <Leaf from={[110, 289]} to={[83, 354]} width={14} start={2000} tone={.73} />
          <Leaf from={[103, 287]} to={[54, 324]} width={-10} start={2100} />

          <Cane from={[61, 216]} to={[75, 131]} width={14} start={1630} />
          <Twig d="M61 216L52 196 29 176 20 151 4 134" start={2070} width={2.1} />
          <Twig d="M32 179L14 169 -5 166M28 174L31 154 39 140" start={2220} width={1.15} />
          <Leaf from={[23, 159]} to={[-8, 98]} width={-11} start={2340} />
          <Leaf from={[32, 152]} to={[52, 87]} width={-13} start={2450} slender tone={.72} />
          <Leaf from={[22, 172]} to={[-33, 162]} width={9} start={2540} />
          <Leaf from={[28, 176]} to={[-10, 229]} width={-15} start={2650} />
          <Leaf from={[42, 188]} to={[27, 255]} width={12} start={2740} slender tone={.76} />

          <Cane from={[75, 131]} to={[83, 68]} width={11} start={2410} />
          <Twig d="M76 131L97 118 117 96 138 88" start={2730} width={2.4} />
          <Twig d="M115 99L146 85 166 84 194 92" start={2920} />
          <Twig d="M99 115L104 93 114 83M138 89L145 78 165 66" start={3010} width={1.1} />
          <Twig d="M157 85l20-9 13-1M122 95l-1 7 2 9" start={3120} width={0.9} />
          <Leaf from={[102, 103]} to={[126, 54]} width={-10} start={3150} slender />
          <Leaf from={[116, 97]} to={[158, 39]} width={12} start={3260} tone={.74} />
          <Leaf from={[145, 78]} to={[208, 40]} width={13} start={3390} />
          <Leaf from={[165, 84]} to={[240, 80]} width={12} start={3490} slender tone={.65} />
          <Leaf from={[173, 86]} to={[232, 124]} width={17} start={3590} />
          <Leaf from={[146, 86]} to={[189, 150]} width={16} start={3720} slender />
          <Leaf from={[137, 90]} to={[140, 138]} width={-10} start={3820} tone={.72} />

          <Twig d="M82 68L87 50 100 37M86 54L73 39" start={3890} width={1.7} />
          <g className="shoot">
            <Leaf from={[83, 51]} to={[20, 34]} width={-12} start={4020} />
            <Leaf from={[78, 45]} to={[56, 6]} width={-11} start={4150} slender tone={.76} />
            <Leaf from={[91, 46]} to={[104, 3]} width={10} start={4280} slender />
            <Leaf from={[95, 42]} to={[155, 14]} width={14} start={4450} />
          </g>
        </g>
      </svg>
    </div>
  );
}

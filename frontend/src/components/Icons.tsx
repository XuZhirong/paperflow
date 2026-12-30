import type { SVGProps } from "react";

type IconProps = SVGProps<SVGSVGElement> & { size?: number };

const base = (size: number): SVGProps<SVGSVGElement> => ({
  width: size,
  height: size,
  viewBox: "0 0 16 16",
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 1.5,
  strokeLinecap: "round",
  strokeLinejoin: "round",
  "aria-hidden": true,
});

/** 精读 — interleaved English-above-Chinese editorial lines */
export function IconModeInterleaved({ size = 14, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <path d="M2.5 3.5H13.5" />
      <path d="M2.5 6.25H10" opacity="0.48" />
      <path d="M2.5 10H13.5" />
      <path d="M2.5 12.75H10.5" opacity="0.48" />
    </svg>
  );
}

/** PDF — crisp original page layout with folded corner */
export function IconModeOriginal({ size = 14, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <path d="M4 2H9.6L12.75 5.15V13.25C12.75 13.66 12.41 14 12 14H4C3.59 14 3.25 13.66 3.25 13.25V2.75C3.25 2.34 3.59 2 4 2Z" />
      <path d="M9.5 2V5.25H12.75" />
      <path d="M5.5 8.5H10.5" opacity="0.65" />
      <path d="M5.5 11H8.75" opacity="0.65" />
    </svg>
  );
}

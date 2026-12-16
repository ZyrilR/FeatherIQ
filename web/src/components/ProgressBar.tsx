"use client";

import React from "react";

interface ProgressBarProps {
  value?: number | null;
  max?: number;
  indeterminate?: boolean;
  label: string;
  heightClassName?: string;
  className?: string;
}

export default function ProgressBar({
  value,
  max = 100,
  indeterminate = false,
  label,
  heightClassName = "h-2.5",
  className = "",
}: ProgressBarProps) {
  const numericValue =
    !indeterminate && typeof value === "number" && Number.isFinite(value)
      ? Math.max(0, Math.min(max, value))
      : undefined;

  return (
    <progress
      aria-label={label}
      max={max}
      {...(numericValue !== undefined ? { value: numericValue } : {})}
      className={`featheriq-progress ${heightClassName} ${className}`.trim()}
    />
  );
}

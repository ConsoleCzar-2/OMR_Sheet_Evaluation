import React, { useCallback, useEffect, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, RotateCcw, X, ZoomIn, ZoomOut } from "lucide-react";

export interface LightboxItem {
  id: string;
  title: string;
  subtitle?: string;
  url: string;
}

interface ImageLightboxModalProps {
  items: LightboxItem[];
  activeIndex: number | null;
  onClose: () => void;
  onNavigate: (nextIndex: number) => void;
}

export const ImageLightboxModal: React.FC<ImageLightboxModalProps> = ({
  items,
  activeIndex,
  onClose,
  onNavigate,
}) => {
  const isOpen = activeIndex !== null && activeIndex >= 0 && activeIndex < items.length;
  const current = isOpen ? items[activeIndex] : null;

  const [zoom, setZoom] = useState<number>(1);
  const [hudVisible, setHudVisible] = useState<boolean>(true);
  const [hudPinned, setHudPinned] = useState<boolean>(false);

  const wheelLockRef = useRef<number>(0);
  const hideTimerRef = useRef<number | null>(null);

  const revealHud = useCallback(() => {
    setHudVisible(true);
    if (hideTimerRef.current !== null) {
      window.clearTimeout(hideTimerRef.current);
    }
    hideTimerRef.current = window.setTimeout(() => {
      setHudVisible(false);
    }, 2200);
  }, []);

  useEffect(() => {
    if (!isOpen) return;
    setZoom(1);
    revealHud();
    return () => {
      if (hideTimerRef.current !== null) {
        window.clearTimeout(hideTimerRef.current);
      }
    };
  }, [isOpen, activeIndex, revealHud]);

  useEffect(() => {
    if (!isOpen || activeIndex === null) return;
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
      } else if (e.key === "ArrowLeft") {
        onNavigate((activeIndex - 1 + items.length) % items.length);
      } else if (e.key === "ArrowRight") {
        onNavigate((activeIndex + 1) % items.length);
      } else if (e.key === "+" || e.key === "=") {
        setZoom((z) => Math.min(4, Number((z + 0.35).toFixed(2))));
        revealHud();
      } else if (e.key === "-") {
        setZoom((z) => Math.max(0.5, Number((z - 0.35).toFixed(2))));
        revealHud();
      } else if (e.key === "0") {
        setZoom(1);
        revealHud();
      }
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [isOpen, activeIndex, items.length, onClose, onNavigate, revealHud]);

  if (!isOpen || !current || activeIndex === null) return null;

  const goPrev = () => onNavigate((activeIndex - 1 + items.length) % items.length);
  const goNext = () => onNavigate((activeIndex + 1) % items.length);

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    if (e.ctrlKey || e.metaKey) {
      e.preventDefault();
      const delta = e.deltaY < 0 ? 0.25 : -0.25;
      setZoom((z) => Math.min(4, Math.max(0.5, Number((z + delta).toFixed(2)))));
      revealHud();
      return;
    }
    if (zoom > 1.05) {
      // Allow natural scrolling inside zoomed image
      return;
    }
    if (items.length <= 1) return;
    const dominant = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
    if (Math.abs(dominant) < 12) return;
    const now = Date.now();
    if (now - wheelLockRef.current < 180) return;
    wheelLockRef.current = now;
    if (dominant > 0) goNext();
    else goPrev();
  };

  const showOverlay = hudVisible || hudPinned;

  return (
    <div
      className="lightbox-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={current.title}
      onClick={onClose}
    >
      <div
        className="lightbox-frame"
        onClick={(e) => e.stopPropagation()}
        onMouseMove={revealHud}
        onMouseEnter={revealHud}
        onMouseLeave={() => {
          if (!hudPinned) setHudVisible(false);
        }}
      >
        {/* WhatsApp-style Floating Auto-Hiding Top Title & Zoom HUD */}
        <div
          className={`lightbox-hud ${showOverlay ? "visible" : "hidden"}`}
          onMouseEnter={() => setHudPinned(true)}
          onMouseLeave={() => {
            setHudPinned(false);
            revealHud();
          }}
        >
          <div className="lightbox-title-group">
            <span className="lightbox-counter tabular">
              {activeIndex + 1} / {items.length}
            </span>
            <span className="lightbox-title">{current.title}</span>
            {current.subtitle && <span className="lightbox-subtitle">{current.subtitle}</span>}
          </div>

          <div className="row" style={{ gap: 6, flexWrap: "nowrap" }}>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.35).toFixed(2))))}
              title="Zoom Out (-)"
            >
              <ZoomOut size={13} />
            </button>
            <button
              type="button"
              className="btn btn-sm tabular"
              style={{ minWidth: 54 }}
              onClick={() => setZoom(1)}
              title="Reset Zoom (0)"
            >
              {Math.round(zoom * 100)}%
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setZoom((z) => Math.min(4, Number((z + 0.35).toFixed(2))))}
              title="Zoom In (+)"
            >
              <ZoomIn size={13} />
            </button>
            {zoom !== 1 && (
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setZoom(1)}
                title="Reset"
              >
                <RotateCcw size={12} />
              </button>
            )}
            <button
              type="button"
              className="btn btn-sm"
              onClick={onClose}
              aria-label="Close overlay"
            >
              <X size={14} />
              Close
            </button>
          </div>
        </div>

        <div className="lightbox-body" onWheel={handleWheel}>
          {items.length > 1 && (
            <button
              type="button"
              className={`lightbox-arrow left ${showOverlay ? "visible" : ""}`}
              onClick={goPrev}
              aria-label="Previous image"
              title="Previous (Left Arrow)"
            >
              <ChevronLeft size={20} strokeWidth={1.6} />
            </button>
          )}

          <div className={`lightbox-img-wrap ${zoom > 1 ? "zoomed" : ""}`}>
            <img
              src={current.url}
              alt={current.title}
              style={
                zoom === 1
                  ? { cursor: "zoom-in" }
                  : {
                      width: `${Math.round(zoom * 72)}%`,
                      maxWidth: "none",
                      maxHeight: "none",
                      cursor: "zoom-out",
                    }
              }
              onClick={() => {
                if (zoom === 1) setZoom(2);
                else setZoom(1);
                revealHud();
              }}
            />
          </div>

          {items.length > 1 && (
            <button
              type="button"
              className={`lightbox-arrow right ${showOverlay ? "visible" : ""}`}
              onClick={goNext}
              aria-label="Next image"
              title="Next (Right Arrow)"
            >
              <ChevronRight size={20} strokeWidth={1.6} />
            </button>
          )}
        </div>
      </div>
    </div>
  );
};

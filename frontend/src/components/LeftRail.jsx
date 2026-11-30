import React, { useState } from 'react';

export const LeftRail = ({
  isOpen = true,
  onClose,
  activeLayers = {
    lstHeat: true,
    ndviVegetation: true,
    driverAttribution: false,
    populationDensity: false,
    discomGrid: false,
  },
  onToggleLayer,
  onSetAllLayers,
  scenarioParams = {
    treeCanopyIncreasePct: 15,
    coolRoofCoveragePct: 35,
    reflectivePavementAreaPct: 20,
    budgetInrLakhs: 250,
  },
  onChangeScenario,
  onRunOptimizer,
  isOptimizing = false,
  interactionMode = 'select',
  setInteractionMode,
  onClearAll,
  onExportGeoJSON,
  _hasDrawnElements = false,
  selectedZonesCount = 0,
  currentCity = 'Pune',
  apiBaseUrl = 'http://127.0.0.1:8000',
  workflowStatus = null,
  isWorkflowLoading = false,
  workflowError = null,
  onRefreshWorkflow,
  onTriggerWorkflow,
}) => {
  const [activeRailTab, setActiveRailTab] = useState('layers'); // 'layers', 'draw', 'sliders', 'ingest'
  const [isLayersAccordionOpen, setIsLayersAccordionOpen] = useState(true);
  const [isDrawingAccordionOpen, setIsDrawingAccordionOpen] = useState(true);
  const [isSlidersAccordionOpen, setIsSlidersAccordionOpen] = useState(true);

  if (!isOpen) return null;

  // Live calculation preview
  const treeCooling = scenarioParams.treeCanopyIncreasePct * 0.06;
  const roofCooling = scenarioParams.coolRoofCoveragePct * 0.035;
  const paveCooling = scenarioParams.reflectivePavementAreaPct * 0.025;
  const rawTotalCooling = treeCooling + roofCooling + paveCooling;
  const budgetFactor = Math.min(1.0, scenarioParams.budgetInrLakhs / 300);
  const liveProjectedCoolingDegC = Number((rawTotalCooling * (0.4 + 0.6 * budgetFactor)).toFixed(2));

  // Count active layers
  const activeCount = Object.values(activeLayers).filter(Boolean).length;
  const totalLayersCount = Object.keys(activeLayers).length;

  const handleToggleAll = () => {
    const shouldEnable = activeCount === 0;
    if (onSetAllLayers) {
      onSetAllLayers(shouldEnable);
    } else {
      Object.keys(activeLayers).forEach(k => {
        if (activeLayers[k] !== shouldEnable) {
          onToggleLayer(k);
        }
      });
    }
  };

  return (
    <>
      {/* Mobile Drawer Backdrop */}
      <div 
        className="fixed inset-0 bg-black/30 backdrop-blur-xs z-40 lg:hidden"
        onClick={onClose}
        aria-hidden="true"
      />

      <aside className="fixed inset-y-0 left-0 z-50 w-[380px] max-w-[90vw] lg:relative lg:inset-auto lg:z-20 flex h-full min-h-0 bg-[#FAF9F6] shadow-lg border-r border-[#EAE6DF] select-none transition-all duration-300 shrink-0 text-slate-800 font-sans">
        {/* Micro Icon Rail (56px) */}
        <div className="w-14 bg-[#F7F5F0] flex flex-col items-center justify-between py-3 border-r border-[#EAE6DF] shrink-0">
          <div className="flex flex-col items-center gap-2 w-full">
            <button
              onClick={() => setActiveRailTab('layers')}
              className={`w-10 h-10 rounded flex items-center justify-center transition-colors ${
                activeRailTab === 'layers' 
                  ? 'bg-emerald-700 text-white font-bold shadow-xs' 
                  : 'text-slate-500 hover:bg-slate-200 hover:text-slate-800'
              }`}
              title="GIS Layers"
            >
              <span className="material-symbols-outlined text-[20px]">layers</span>
            </button>

            <button
              onClick={() => setActiveRailTab('draw')}
              className={`w-10 h-10 rounded flex items-center justify-center transition-colors ${
                activeRailTab === 'draw' 
                  ? 'bg-emerald-700 text-white font-bold shadow-xs' 
                  : 'text-slate-500 hover:bg-slate-200 hover:text-slate-800'
              }`}
              title="Spatial Drawing Tools"
            >
              <span className="material-symbols-outlined text-[20px]">gesture</span>
            </button>

            <button
              onClick={() => setActiveRailTab('sliders')}
              className={`w-10 h-10 rounded flex items-center justify-center transition-colors ${
                activeRailTab === 'sliders' 
                  ? 'bg-emerald-700 text-white font-bold shadow-xs' 
                  : 'text-slate-500 hover:bg-slate-200 hover:text-slate-800'
              }`}
              title="Intervention Sliders"
            >
              <span className="material-symbols-outlined text-[20px]">tune</span>
            </button>

            <button
              onClick={() => setActiveRailTab('ingest')}
              className={`w-10 h-10 rounded flex items-center justify-center transition-colors ${
                activeRailTab === 'ingest' 
                  ? 'bg-emerald-700 text-white font-bold shadow-xs' 
                  : 'text-slate-500 hover:bg-slate-200 hover:text-slate-800'
              }`}
              title="AWS Dataset Processing & Pipeline"
            >
              <span className="material-symbols-outlined text-[20px]">sensors</span>
            </button>
          </div>

          <div className="flex flex-col items-center gap-2 w-full">
            {/* Close / Collapse Button */}
            <button
              onClick={onClose}
              className="w-10 h-10 rounded flex items-center justify-center text-slate-400 hover:bg-slate-200 hover:text-slate-800 transition-colors"
              title="Collapse Panel"
            >
              <span className="material-symbols-outlined text-[20px]">first_page</span>
            </button>
          </div>
        </div>

        {/* Expandable Controls Shelf */}
        <div className="flex-1 bg-slate-100 flex flex-col h-full overflow-y-auto overflow-x-hidden">
          {/* Shelf Header */}
          <div className="p-3 bg-white flex flex-col gap-2 border-b border-slate-200 sticky top-0 z-10 shadow-xs">
            <div className="flex items-center justify-between">
              <div>
                <span className="text-[10px] uppercase tracking-wider text-slate-500 font-bold">
                  {activeRailTab === 'layers' && 'Spatial Overlays'}
                  {activeRailTab === 'draw' && 'Spatial Action Tools'}
                  {activeRailTab === 'sliders' && 'Mitigation Levers'}
                  {activeRailTab === 'ingest' && 'AWS Processing Pipeline'}
                </span>
                <h2 className="font-sans text-sm font-bold text-slate-900 leading-tight">
                  {activeRailTab === 'layers' && 'Raster & Vector Controls'}
                  {activeRailTab === 'draw' && 'Drawing & Selection Levers'}
                  {activeRailTab === 'sliders' && 'Microclimate Sliders'}
                  {activeRailTab === 'ingest' && 'Dataset Ingestion & Status'}
                </h2>
              </div>
              <div className="flex items-center gap-1.5">
                <span className="inline-flex items-center gap-1 text-[10px] font-mono font-bold text-emerald-800 bg-emerald-100 px-2 py-0.5 rounded">
                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-600 animate-pulse" />
                  Landsat-9
                </span>
                <button 
                  onClick={onClose}
                  className="p-1 rounded text-slate-400 hover:bg-slate-100 transition-colors"
                  title="Collapse Shelf"
                >
                  <span className="material-symbols-outlined text-[18px]">chevron_left</span>
                </button>
              </div>
            </div>

            {/* Shelf Top Tab Switcher Bar */}
            <div className="grid grid-cols-4 gap-1 p-0.5 bg-slate-100 rounded border border-slate-200 text-xs">
              <button
                onClick={() => setActiveRailTab('layers')}
                className={`py-1 rounded font-bold transition-all text-center ${
                  activeRailTab === 'layers' ? 'bg-white text-emerald-800 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Layers
              </button>
              <button
                onClick={() => setActiveRailTab('draw')}
                className={`py-1 rounded font-bold transition-all text-center ${
                  activeRailTab === 'draw' ? 'bg-white text-emerald-800 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Tools
              </button>
              <button
                onClick={() => setActiveRailTab('sliders')}
                className={`py-1 rounded font-bold transition-all text-center ${
                  activeRailTab === 'sliders' ? 'bg-white text-emerald-800 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Sliders
              </button>
              <button
                onClick={() => setActiveRailTab('ingest')}
                className={`py-1 rounded font-bold transition-all text-center ${
                  activeRailTab === 'ingest' ? 'bg-white text-emerald-800 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Pipeline
              </button>
            </div>
          </div>

          <div className="p-3.5 flex flex-col gap-3.5 flex-1">
            {/* SECTION 1: MAP LAYERS ACCORDION */}
            {(activeRailTab === 'layers' || activeRailTab === 'all') && (
            <div className="bg-white rounded border border-slate-200 overflow-hidden shadow-xs">
              <div 
                className="flex items-center justify-between p-2.5 cursor-pointer hover:bg-slate-50 transition-colors select-none"
                onClick={() => setIsLayersAccordionOpen(!isLayersAccordionOpen)}
              >
                <div className="flex items-center gap-1.5">
                  <span className={`material-symbols-outlined text-[18px] text-emerald-700 transition-transform duration-200 ${isLayersAccordionOpen ? '' : '-rotate-90'}`}>
                    expand_more
                  </span>
                  <span className="text-xs font-bold text-slate-900 uppercase tracking-wider">
                    Core Layers
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-[11px] text-emerald-700 font-bold">
                    {activeCount} of {totalLayersCount} Active
                  </span>
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      handleToggleAll();
                    }}
                    className="px-2 py-0.5 rounded text-[10px] font-bold bg-slate-100 hover:bg-slate-200 text-slate-700 transition-colors"
                  >
                    {activeCount > 0 ? 'Hide All' : 'Show All'}
                  </button>
                </div>
              </div>

              {isLayersAccordionOpen && (
                <div className="flex flex-col gap-1.5 p-2.5 border-t border-slate-100">
                  {/* Layer 1: LST Heat */}
                  <div className="flex items-center justify-between p-2 rounded bg-slate-50 hover:bg-slate-100 transition-colors">
                    <div className="flex items-center gap-2">
                      <span className="w-2.5 h-2.5 rounded-full bg-rose-500 shrink-0" />
                      <div className="flex flex-col text-left">
                        <span className="font-sans font-bold text-xs text-slate-900 leading-tight">
                          Surface Heat Field (LST)
                        </span>
                        <span className="text-[10px] text-slate-500 font-medium">
                          Landsat 9 TIRS • 30m grid
                        </span>
                      </div>
                    </div>
                    {/* High-contrast smooth toggle switch */}
                    <button
                      onClick={() => onToggleLayer('lstHeat')}
                      className={`relative inline-flex h-5 w-9 shrink-0 cursor-pointer rounded-full border transition-colors duration-200 ease-in-out ${
                        activeLayers.lstHeat ? 'bg-emerald-700 border-emerald-700' : 'bg-slate-300 border-slate-300'
                      }`}
                      role="switch"
                      aria-checked={activeLayers.lstHeat}
                    >
                      <span className={`pointer-events-none inline-block h-4 w-4 transform rounded-full bg-white shadow-xs transition duration-200 ease-in-out ${
                        activeLayers.lstHeat ? 'translate-x-4' : 'translate-x-0'
                      }`} />
                    </button>
                  </div>

                  {/* Layer 2: NDVI Vegetation */}
                  <div className="flex items-center justify-between p-2 rounded bg-slate-50 hover:bg-slate-100 transition-colors">
                    <div className="flex items-center gap-2">
                      <span className="w-2.5 h-2.5 rounded-full bg-emerald-600 shrink-0" />
                      <div className="flex flex-col text-left">
                        <span className="font-sans font-bold text-xs text-slate-900 leading-tight">
                          Vegetation Canopy (NDVI)
                        </span>
                        <span className="text-[10px] text-slate-500 font-medium">
                          Sentinel-2 Multi-Spectral
                        </span>
                      </div>
                    </div>
                    <button
                      onClick={() => onToggleLayer('ndviVegetation')}
                      className={`relative inline-flex h-5 w-9 shrink-0 cursor-pointer rounded-full border transition-colors duration-200 ease-in-out ${
                        activeLayers.ndviVegetation ? 'bg-emerald-700 border-emerald-700' : 'bg-slate-300 border-slate-300'
                      }`}
                      role="switch"
                      aria-checked={activeLayers.ndviVegetation}
                    >
                      <span className={`pointer-events-none inline-block h-4 w-4 transform rounded-full bg-white shadow-xs transition duration-200 ease-in-out ${
                        activeLayers.ndviVegetation ? 'translate-x-4' : 'translate-x-0'
                      }`} />
                    </button>
                  </div>

                  {/* Layer 3: Driver Attribution */}
                  <div className="flex items-center justify-between p-2 rounded bg-slate-50 hover:bg-slate-100 transition-colors">
                    <div className="flex items-center gap-2">
                      <span className="w-2.5 h-2.5 rounded-full bg-amber-500 shrink-0" />
                      <div className="flex flex-col text-left">
                        <span className="font-sans font-bold text-xs text-slate-900 leading-tight">
                          Heat Driver Attribution
                        </span>
                        <span className="text-[10px] text-slate-500 font-medium">
                          Anomaly magnitude vectors
                        </span>
                      </div>
                    </div>
                    <button
                      onClick={() => onToggleLayer('driverAttribution')}
                      className={`relative inline-flex h-5 w-9 shrink-0 cursor-pointer rounded-full border transition-colors duration-200 ease-in-out ${
                        activeLayers.driverAttribution ? 'bg-emerald-700 border-emerald-700' : 'bg-slate-300 border-slate-300'
                      }`}
                      role="switch"
                      aria-checked={activeLayers.driverAttribution}
                    >
                      <span className={`pointer-events-none inline-block h-4 w-4 transform rounded-full bg-white shadow-xs transition duration-200 ease-in-out ${
                        activeLayers.driverAttribution ? 'translate-x-4' : 'translate-x-0'
                      }`} />
                    </button>
                  </div>

                  {/* Layer 4: Population Vulnerability */}
                  <div className="flex items-center justify-between p-2 rounded bg-slate-50 hover:bg-slate-100 transition-colors">
                    <div className="flex items-center gap-2">
                      <span className="w-2.5 h-2.5 rounded-full bg-purple-600 shrink-0" />
                      <div className="flex flex-col text-left">
                        <span className="font-sans font-bold text-xs text-slate-900 leading-tight">
                          Population Heat Vulnerability
                        </span>
                        <span className="text-[10px] text-slate-500 font-medium">
                          Socio-demographic exposure
                        </span>
                      </div>
                    </div>
                    <button
                      onClick={() => onToggleLayer('populationDensity')}
                      className={`relative inline-flex h-5 w-9 shrink-0 cursor-pointer rounded-full border transition-colors duration-200 ease-in-out ${
                        activeLayers.populationDensity ? 'bg-emerald-700 border-emerald-700' : 'bg-slate-300 border-slate-300'
                      }`}
                      role="switch"
                      aria-checked={activeLayers.populationDensity}
                    >
                      <span className={`pointer-events-none inline-block h-4 w-4 transform rounded-full bg-white shadow-xs transition duration-200 ease-in-out ${
                        activeLayers.populationDensity ? 'translate-x-4' : 'translate-x-0'
                      }`} />
                    </button>
                  </div>

                  {/* Layer 5: DISCOM Grid Stress */}
                  <div className="flex items-center justify-between p-2 rounded bg-slate-50 hover:bg-slate-100 transition-colors">
                    <div className="flex items-center gap-2">
                      <span className="w-2.5 h-2.5 rounded-full bg-sky-700 shrink-0" />
                      <div className="flex flex-col text-left">
                        <span className="font-sans font-bold text-xs text-slate-900 leading-tight">
                          DISCOM Grid Power Draw
                        </span>
                        <span className="text-[10px] text-slate-500 font-medium">
                          AC cooling peak electrical load
                        </span>
                      </div>
                    </div>
                    <button
                      onClick={() => onToggleLayer('discomGrid')}
                      className={`relative inline-flex h-5 w-9 shrink-0 cursor-pointer rounded-full border transition-colors duration-200 ease-in-out ${
                        activeLayers.discomGrid ? 'bg-emerald-700 border-emerald-700' : 'bg-slate-300 border-slate-300'
                      }`}
                      role="switch"
                      aria-checked={activeLayers.discomGrid}
                    >
                      <span className={`pointer-events-none inline-block h-4 w-4 transform rounded-full bg-white shadow-xs transition duration-200 ease-in-out ${
                        activeLayers.discomGrid ? 'translate-x-4' : 'translate-x-0'
                      }`} />
                    </button>
                  </div>
                </div>
              )}
            </div>
            )}

            {/* SECTION 2: SPATIAL DRAWING & SELECTION TOOLS */}
            {(activeRailTab === 'draw' || activeRailTab === 'all') && (
            <div className="bg-white rounded border border-slate-200 overflow-hidden shadow-xs">
              <div 
                className="flex items-center justify-between p-2.5 cursor-pointer hover:bg-slate-50 transition-colors select-none"
                onClick={() => setIsDrawingAccordionOpen(!isDrawingAccordionOpen)}
              >
                <div className="flex items-center gap-1.5">
                  <span className={`material-symbols-outlined text-[18px] text-emerald-700 transition-transform duration-200 ${isDrawingAccordionOpen ? '' : '-rotate-90'}`}>
                    expand_more
                  </span>
                  <span className="text-xs font-bold text-slate-900 uppercase tracking-wider">
                    Interactive Drawing Tools
                  </span>
                </div>
                {selectedZonesCount > 0 && (
                  <span className="text-[10px] font-bold bg-emerald-100 text-emerald-800 px-1.5 py-0.5 rounded">
                    {selectedZonesCount} Selected
                  </span>
                )}
              </div>

              {isDrawingAccordionOpen && (
                <div className="p-2.5 border-t border-slate-100 flex flex-col gap-2">
                  <div className="grid grid-cols-2 gap-1.5">
                    {/* Primary Tool: Pan & Navigate Mode */}
                    <button
                      onClick={() => setInteractionMode('navigate')}
                      className={`col-span-2 flex items-center justify-center gap-2 p-2 rounded text-xs font-bold border transition-all ${
                        interactionMode === 'navigate'
                          ? 'bg-slate-800 text-white border-slate-800 shadow-xs'
                          : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                      }`}
                      title="Navigate and pan map without accidental ward selection"
                    >
                      <span className="material-symbols-outlined text-[16px]">pan_tool</span>
                      <span>Pan & Navigate Mode {interactionMode === 'navigate' && '✓'}</span>
                    </button>

                    <button
                      onClick={() => setInteractionMode(interactionMode === 'select' ? 'navigate' : 'select')}
                      className={`flex items-center gap-1.5 p-2 rounded text-xs font-bold border transition-all ${
                        interactionMode === 'select'
                          ? 'bg-emerald-700 text-white border-emerald-700 shadow-xs'
                          : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                      }`}
                      title="Click any ward polygon to toggle selection for scenario simulation"
                    >
                      <span className="material-symbols-outlined text-[16px]">touch_app</span>
                      <span>Ward Select {interactionMode === 'select' && '✓'}</span>
                    </button>

                    <button
                      onClick={() => setInteractionMode(interactionMode === 'lasso' ? 'navigate' : 'lasso')}
                      className={`flex items-center gap-1.5 p-2 rounded text-xs font-bold border transition-all ${
                        interactionMode === 'lasso'
                          ? 'bg-emerald-700 text-white border-emerald-700 shadow-xs'
                          : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                      }`}
                      title="Draw a freehand loop on the map to select multiple wards"
                    >
                      <span className="material-symbols-outlined text-[16px]">gesture</span>
                      <span>Multi Lasso {interactionMode === 'lasso' && '✓'}</span>
                    </button>

                    <button
                      onClick={() => setInteractionMode(interactionMode === 'point' ? 'navigate' : 'point')}
                      className={`flex items-center gap-1.5 p-2 rounded text-xs font-bold border transition-all ${
                        interactionMode === 'point'
                          ? 'bg-emerald-700 text-white border-emerald-700 shadow-xs'
                          : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                      }`}
                      title="Click anywhere to plant virtual tree canopy cooling points"
                    >
                      <span className="material-symbols-outlined text-[16px]">park</span>
                      <span>Plant Trees {interactionMode === 'point' && '✓'}</span>
                    </button>

                    <button
                      onClick={() => setInteractionMode(interactionMode === 'polygon' ? 'navigate' : 'polygon')}
                      className={`flex items-center gap-1.5 p-2 rounded text-xs font-bold border transition-all ${
                        interactionMode === 'polygon'
                          ? 'bg-emerald-700 text-white border-emerald-700 shadow-xs'
                          : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                      }`}
                      title="Click points on the map and double-click to close a cool roof polygon"
                    >
                      <span className="material-symbols-outlined text-[16px]">format_paint</span>
                      <span>Cool Parcel {interactionMode === 'polygon' && '✓'}</span>
                    </button>
                  </div>

                  <div className="pt-1 border-t border-slate-100">
                    <button
                      onClick={onClearAll}
                      className="w-full py-1.5 px-2.5 bg-rose-50 text-rose-700 hover:bg-rose-100 rounded text-xs font-bold transition-colors flex items-center justify-center border border-rose-200"
                      title="Clear all selections and drawn interventions"
                    >
                      <span className="material-symbols-outlined text-[15px]">delete</span>
                      <span className="ml-1">Clear Canvas & Selections</span>
                    </button>
                  </div>
                </div>
              )}
            </div>
            )}

            {/* SECTION 3: INTERVENTION LEVERS (SLIDERS) */}
            {(activeRailTab === 'sliders' || activeRailTab === 'all') && (
            <div className="bg-white rounded border border-slate-200 overflow-hidden shadow-xs">
              <div 
                className="flex items-center justify-between p-2.5 cursor-pointer hover:bg-slate-50 transition-colors select-none"
                onClick={() => setIsSlidersAccordionOpen(!isSlidersAccordionOpen)}
              >
                <div className="flex items-center gap-1.5">
                  <span className={`material-symbols-outlined text-[18px] text-emerald-700 transition-transform duration-200 ${isSlidersAccordionOpen ? '' : '-rotate-90'}`}>
                    expand_more
                  </span>
                  <span className="text-xs font-bold text-slate-900 uppercase tracking-wider">
                    Cooling Sliders
                  </span>
                </div>
                <span className="font-mono text-xs font-bold text-emerald-700">
                  -{liveProjectedCoolingDegC}°C
                </span>
              </div>

              {isSlidersAccordionOpen && (
                <div className="p-3 border-t border-slate-100 flex flex-col gap-3">
                  {/* Slider 1: Tree Canopy */}
                  <div className="flex flex-col gap-1">
                    <div className="flex justify-between text-xs">
                      <span className="font-semibold text-slate-800 flex items-center gap-1">
                        <span className="material-symbols-outlined text-[15px] text-emerald-700">park</span>
                        <span>Urban Tree Canopy</span>
                      </span>
                      <span className="font-mono font-bold text-emerald-700">
                        +{scenarioParams.treeCanopyIncreasePct}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min="0"
                      max="40"
                      step="5"
                      value={scenarioParams.treeCanopyIncreasePct}
                      onChange={(e) => onChangeScenario({ ...scenarioParams, treeCanopyIncreasePct: Number(e.target.value) })}
                      className="w-full accent-emerald-700 h-1.5 rounded bg-slate-200 cursor-pointer"
                    />
                  </div>

                  {/* Slider 2: Cool Roofs */}
                  <div className="flex flex-col gap-1">
                    <div className="flex justify-between text-xs">
                      <span className="font-semibold text-slate-800 flex items-center gap-1">
                        <span className="material-symbols-outlined text-[15px] text-rose-600">roofing</span>
                        <span>Cool Roof Albedo (SRI &gt; 104)</span>
                      </span>
                      <span className="font-mono font-bold text-rose-600">
                        +{scenarioParams.coolRoofCoveragePct}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min="0"
                      max="80"
                      step="5"
                      value={scenarioParams.coolRoofCoveragePct}
                      onChange={(e) => onChangeScenario({ ...scenarioParams, coolRoofCoveragePct: Number(e.target.value) })}
                      className="w-full accent-rose-600 h-1.5 rounded bg-slate-200 cursor-pointer"
                    />
                  </div>

                  {/* Slider 3: Reflective Pavements */}
                  <div className="flex flex-col gap-1">
                    <div className="flex justify-between text-xs">
                      <span className="font-semibold text-slate-800 flex items-center gap-1">
                        <span className="material-symbols-outlined text-[15px] text-sky-700">water_drop</span>
                        <span>Permeable Pavement</span>
                      </span>
                      <span className="font-mono font-bold text-sky-700">
                        +{scenarioParams.reflectivePavementAreaPct}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min="0"
                      max="50"
                      step="5"
                      value={scenarioParams.reflectivePavementAreaPct}
                      onChange={(e) => onChangeScenario({ ...scenarioParams, reflectivePavementAreaPct: Number(e.target.value) })}
                      className="w-full accent-sky-700 h-1.5 rounded bg-slate-200 cursor-pointer"
                    />
                  </div>

                  {/* Slider 4: Municipal CapEx Budget */}
                  <div className="flex flex-col gap-1">
                    <div className="flex justify-between text-xs">
                      <span className="font-semibold text-slate-800">CapEx Allocation</span>
                      <span className="font-mono font-bold text-slate-900">
                        ₹{scenarioParams.budgetInrLakhs}L
                      </span>
                    </div>
                    <input
                      type="range"
                      min="50"
                      max="1000"
                      step="50"
                      value={scenarioParams.budgetInrLakhs}
                      onChange={(e) => onChangeScenario({ ...scenarioParams, budgetInrLakhs: Number(e.target.value) })}
                      className="w-full accent-emerald-700 h-1.5 rounded bg-slate-200 cursor-pointer"
                    />
                  </div>

                  {/* Action: Run Optimizer Button */}
                  <button
                    onClick={onRunOptimizer}
                    disabled={isOptimizing}
                    className="w-full py-2 bg-emerald-800 text-white font-bold text-xs rounded-lg hover:bg-emerald-900 transition-colors shadow-xs flex items-center justify-center gap-1.5 disabled:opacity-60"
                  >
                    <span className="material-symbols-outlined text-[16px]">play_arrow</span>
                    <span>
                      {isOptimizing 
                        ? 'Optimizing Physics...' 
                        : selectedZonesCount === 1 
                          ? 'Run Optimizer for Selected Ward' 
                          : selectedZonesCount > 1 
                            ? `Run Optimizer for ${selectedZonesCount} Wards` 
                            : 'Run Cooling Optimizer (Whole City)'}
                    </span>
                  </button>
                </div>
              )}
            </div>
            )}

            {/* SECTION 4: AWS DATASET PROCESSING & PIPELINE STATUS */}
            {(activeRailTab === 'ingest' || activeRailTab === 'all') && (
            <div className="flex flex-col gap-3 font-sans text-xs">
              
              {/* 4.1 Loading State */}
              {isWorkflowLoading && !workflowStatus && (
                <div className="p-4 bg-white rounded-lg border border-slate-200 flex flex-col items-center justify-center gap-2 shadow-xs text-center">
                  <div className="w-6 h-6 border-2 border-emerald-600 border-t-transparent rounded-full animate-spin" />
                  <span className="font-bold text-slate-800 text-xs">Querying AWS Processing Workflow...</span>
                  <span className="text-[10px] text-slate-500">Checking Step Functions executions & S3 dataset outputs for {currentCity}</span>
                </div>
              )}

              {/* 4.2 Error State */}
              {workflowError && !workflowStatus && (
                <div className="p-3.5 bg-rose-50 rounded-lg border border-rose-200 flex flex-col gap-2 shadow-xs text-rose-800">
                  <div className="flex items-center gap-2 font-bold text-xs">
                    <span className="material-symbols-outlined text-[18px] text-rose-600">error</span>
                    <span>Workflow Connection Failed</span>
                  </div>
                  <span className="text-[11px] text-rose-700">{workflowError}</span>
                  {onRefreshWorkflow && (
                    <button
                      onClick={onRefreshWorkflow}
                      className="mt-1 px-3 py-1 bg-white border border-rose-300 rounded text-rose-800 font-bold hover:bg-rose-100 transition-colors self-start text-[11px]"
                    >
                      Retry Workflow Sync
                    </button>
                  )}
                </div>
              )}

              {/* 4.3 Active Workflow Card */}
              {workflowStatus && (
                <>
                  {/* Status & Storage Header Banner */}
                  <div className="p-3 bg-white rounded-lg border border-slate-200 shadow-xs flex flex-col gap-2.5">
                    <div className="flex items-center justify-between pb-2 border-b border-slate-100">
                      <div className="flex items-center gap-1.5">
                        <span className="material-symbols-outlined text-emerald-700 text-[18px]">cloud_sync</span>
                        <span className="font-bold text-xs text-slate-900 uppercase tracking-wider">
                          Pipeline Workflow
                        </span>
                      </div>
                      <div className="flex items-center gap-1">
                        {onRefreshWorkflow && (
                          <button
                            onClick={onRefreshWorkflow}
                            disabled={isWorkflowLoading}
                            title="Refresh workflow status"
                            className="p-1 rounded text-slate-500 hover:text-slate-800 hover:bg-slate-100 transition-colors"
                          >
                            <span className={`material-symbols-outlined text-[16px] ${isWorkflowLoading ? 'animate-spin' : ''}`}>
                              refresh
                            </span>
                          </button>
                        )}
                        {onTriggerWorkflow && (
                          <button
                            onClick={onTriggerWorkflow}
                            title="Trigger / Re-run AWS Processing Workflow"
                            className="px-2 py-0.5 bg-emerald-700 hover:bg-emerald-800 text-white rounded text-[10px] font-bold flex items-center gap-1 transition-colors shadow-xs"
                          >
                            <span className="material-symbols-outlined text-[14px]">play_arrow</span>
                            <span>Run</span>
                          </button>
                        )}
                      </div>
                    </div>

                    {/* Current Overall Status Badge */}
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-2">
                        <span className="text-[11px] font-bold text-slate-600">Status:</span>
                        <span className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded font-mono font-bold text-[10px] ${
                          workflowStatus.current_status === 'Results available'
                            ? 'bg-emerald-100 text-emerald-800 border border-emerald-300'
                            : workflowStatus.current_status === 'Processing failed'
                            ? 'bg-rose-100 text-rose-800 border border-rose-300'
                            : 'bg-blue-100 text-blue-800 border border-blue-300 animate-pulse'
                        }`}>
                          <span className={`w-1.5 h-1.5 rounded-full ${
                            workflowStatus.current_status === 'Results available'
                              ? 'bg-emerald-600'
                              : workflowStatus.current_status === 'Processing failed'
                              ? 'bg-rose-600'
                              : 'bg-blue-600 animate-ping'
                          }`} />
                          {workflowStatus.current_status}
                        </span>
                      </div>

                      {/* Storage Mode Pill */}
                      <span className={`text-[10px] font-mono px-2 py-0.5 rounded font-bold ${
                        workflowStatus.storage_backend === 'S3'
                          ? 'bg-amber-100 text-amber-900 border border-amber-300'
                          : 'bg-slate-100 text-slate-700 border border-slate-300'
                      }`} title={workflowStatus.storage_backend === 'S3' ? `Amazon S3: ${workflowStatus.bucket || 'Configured'}` : 'Local File System Mode'}>
                        {workflowStatus.storage_backend === 'S3' ? 'S3 Storage' : 'Local Storage'}
                      </span>
                    </div>

                    {workflowStatus.execution_id && (
                      <div className="text-[10px] font-mono text-slate-500 truncate flex items-center justify-between bg-slate-50 p-1.5 rounded border border-slate-200">
                        <span className="font-semibold text-slate-600">Execution:</span>
                        <span className="truncate max-w-[200px]" title={workflowStatus.execution_id}>{workflowStatus.execution_id}</span>
                      </div>
                    )}
                  </div>

                  {/* 4.4 Step-by-Step Processing Timeline (The 7 Required Statuses) */}
                  <div className="p-3 bg-white rounded-lg border border-slate-200 shadow-xs flex flex-col gap-2">
                    <span className="font-bold text-xs text-slate-900 uppercase tracking-wider pb-1.5 border-b border-slate-100">
                      Processing Pipeline Stages
                    </span>
                    <div className="flex flex-col gap-1.5 pt-1">
                      {(workflowStatus.statuses || []).map((step, idx) => {
                        const isDone = step.completed;
                        const isCurrent = step.in_progress;
                        return (
                          <div
                            key={step.name || idx}
                            className={`flex items-center justify-between p-1.5 rounded border transition-colors ${
                              isCurrent
                                ? 'bg-blue-50 border-blue-200 text-blue-900 font-bold'
                                : isDone
                                ? 'bg-emerald-50/60 border-emerald-100 text-slate-800'
                                : 'bg-slate-50/50 border-slate-100 text-slate-400'
                            }`}
                          >
                            <div className="flex items-center gap-2">
                              {isDone ? (
                                <span className="w-4 h-4 rounded-full bg-emerald-600 text-white flex items-center justify-center text-[10px] font-bold">
                                  ✓
                                </span>
                              ) : isCurrent ? (
                                <div className="w-4 h-4 rounded-full border-2 border-blue-600 border-t-transparent animate-spin" />
                              ) : (
                                <span className="w-4 h-4 rounded-full border border-slate-300 bg-white flex items-center justify-center text-[9px] text-slate-400 font-mono">
                                  {idx + 1}
                                </span>
                              )}
                              <span className="text-[11px]">{step.name}</span>
                            </div>
                            <span className="text-[9px] font-mono uppercase text-slate-400">
                              {step.stage || (isDone ? 'COMPLETE' : isCurrent ? 'RUNNING' : 'PENDING')}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  {/* 4.5 S3-Backed Output References (Secure Backend APIs) */}
                  {workflowStatus.outputs && Object.keys(workflowStatus.outputs).length > 0 && (
                    <div className="p-3 bg-white rounded-lg border border-slate-200 shadow-xs flex flex-col gap-2.5">
                      <div className="flex items-center justify-between pb-1.5 border-b border-slate-100">
                        <span className="font-bold text-xs text-slate-900 uppercase tracking-wider">
                          S3 & Local Dataset Outputs
                        </span>
                        <span className="text-[10px] font-mono text-emerald-800 bg-emerald-100 px-1.5 py-0.5 rounded font-bold">
                          {Object.values(workflowStatus.outputs).filter(o => o.exists).length} Available
                        </span>
                      </div>

                      <div className="flex flex-col gap-2">
                        {Object.entries(workflowStatus.outputs).map(([k, out]) => (
                          <div key={k} className="p-2 rounded border border-slate-200 bg-slate-50/70 flex flex-col gap-1">
                            <div className="flex items-center justify-between">
                              <span className="font-bold text-slate-900 text-[11px] truncate" title={out.name}>
                                {out.name}
                              </span>
                              <span className="px-1.5 py-0.2 rounded text-[9px] font-mono font-bold bg-white border border-slate-200 text-slate-700">
                                {out.format}
                              </span>
                            </div>
                            <div className="flex items-center justify-between text-[10px] text-slate-500 font-mono">
                              <span>CRS: {out.crs?.split(' ')[0] || 'EPSG:4326'}</span>
                              <span>{out.size_bytes ? `${Math.round(out.size_bytes / 1024)} KB` : 'Cataloged'}</span>
                            </div>
                            {out.s3_key && (
                              <div className="text-[9px] font-mono text-slate-500 truncate" title={out.s3_key}>
                                S3: {out.s3_key}
                              </div>
                            )}
                            <div className="mt-1 flex items-center justify-between pt-1 border-t border-slate-200/60">
                              <span className="text-[9px] text-slate-500 font-sans italic">{out.title}</span>
                              <a
                                href={`${apiBaseUrl}${out.download_url}`}
                                download={out.name}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="px-2 py-0.5 bg-white border border-slate-300 rounded text-slate-800 hover:bg-emerald-50 hover:border-emerald-300 hover:text-emerald-800 text-[10px] font-bold flex items-center gap-1 transition-colors"
                              >
                                <span className="material-symbols-outlined text-[13px]">download</span>
                                <span>Get</span>
                              </a>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* 4.6 Processing Timestamp & Dataset Metadata */}
                  {workflowStatus.dataset_metadata && (
                    <div className="p-3 bg-white rounded-lg border border-slate-200 shadow-xs flex flex-col gap-2 text-xs">
                      <span className="font-bold text-xs text-slate-900 uppercase tracking-wider pb-1.5 border-b border-slate-100">
                        Dataset Metadata & Sensors
                      </span>
                      <div className="grid grid-cols-2 gap-2 text-[11px]">
                        <div className="p-1.5 bg-slate-50 rounded border border-slate-200">
                          <span className="text-[9px] text-slate-500 uppercase font-semibold block">Sensors</span>
                          <span className="font-bold text-slate-800 text-[10px]">Landsat-9 / Sentinel-2</span>
                        </div>
                        <div className="p-1.5 bg-slate-50 rounded border border-slate-200">
                          <span className="text-[9px] text-slate-500 uppercase font-semibold block">Resolution</span>
                          <span className="font-bold text-slate-800 text-[10px]">30m Thermal Grid</span>
                        </div>
                        <div className="p-1.5 bg-slate-50 rounded border border-slate-200">
                          <span className="text-[9px] text-slate-500 uppercase font-semibold block">Total Zones</span>
                          <span className="font-bold text-slate-800 text-[10px] font-mono">{workflowStatus.dataset_metadata.zones_count} Cadastral Zones</span>
                        </div>
                        <div className="p-1.5 bg-slate-50 rounded border border-slate-200">
                          <span className="text-[9px] text-slate-500 uppercase font-semibold block">Coordinate Ref</span>
                          <span className="font-bold text-slate-800 text-[10px] font-mono">EPSG:4326 (WGS84)</span>
                        </div>
                      </div>
                      <div className="text-[9px] font-mono text-slate-500 bg-slate-50 p-1.5 rounded border border-slate-200">
                        <span className="font-semibold text-slate-600">Processed UTC: </span>
                        <span>{workflowStatus.dataset_metadata.last_processed_at || workflowStatus.timestamp}</span>
                      </div>
                    </div>
                  )}

                  {/* 4.7 Actual Scientific Heat Predictions & Recommendations */}
                  {workflowStatus.predictions && (
                    <div className="p-3 bg-white rounded-lg border border-slate-200 shadow-xs flex flex-col gap-2.5">
                      <div className="flex items-center justify-between pb-1.5 border-b border-slate-100">
                        <span className="font-bold text-xs text-slate-900 uppercase tracking-wider">
                          Actual Heat Analysis & AI
                        </span>
                        <span className="text-[10px] font-mono text-slate-500 font-bold">
                          {workflowStatus.predictions.total_zones} Zones
                        </span>
                      </div>

                      {/* Stat Tiles */}
                      <div className="grid grid-cols-3 gap-1.5 text-center">
                        <div className="p-1.5 bg-rose-50 border border-rose-200 rounded">
                          <span className="text-[9px] text-rose-700 font-bold uppercase block">Mean LST</span>
                          <span className="text-xs font-mono font-extrabold text-rose-900">{workflowStatus.predictions.mean_lst_c}°C</span>
                        </div>
                        <div className="p-1.5 bg-amber-50 border border-amber-200 rounded">
                          <span className="text-[9px] text-amber-700 font-bold uppercase block">Max Peak</span>
                          <span className="text-xs font-mono font-extrabold text-amber-900">{workflowStatus.predictions.max_lst_c}°C</span>
                        </div>
                        <div className="p-1.5 bg-emerald-50 border border-emerald-200 rounded">
                          <span className="text-[9px] text-emerald-700 font-bold uppercase block">Mean NDVI</span>
                          <span className="text-xs font-mono font-extrabold text-emerald-900">{workflowStatus.predictions.mean_ndvi}</span>
                        </div>
                      </div>

                      {/* Hottest Zone Card */}
                      {workflowStatus.predictions.hottest_zone && (
                        <div className="p-2 bg-slate-50 rounded border border-slate-200 flex flex-col gap-0.5">
                          <div className="flex justify-between items-center">
                            <span className="text-[10px] font-bold text-rose-800 uppercase flex items-center gap-1">
                              <span className="material-symbols-outlined text-[14px]">local_fire_department</span>
                              Hottest Ward
                            </span>
                            <span className="text-xs font-mono font-bold text-rose-700">
                              {workflowStatus.predictions.hottest_zone.lst_c}°C
                            </span>
                          </div>
                          <span className="font-bold text-slate-900 text-xs truncate">
                            {workflowStatus.predictions.hottest_zone.name}
                          </span>
                        </div>
                      )}

                      {/* Calibrated Mitigation Recommendations */}
                      {workflowStatus.recommendations && (
                        <div className="flex flex-col gap-1.5 pt-1 border-t border-slate-100">
                          <span className="text-[10px] font-bold text-slate-700 uppercase tracking-wider">
                            Recommended Interventions
                          </span>
                          <div className="grid grid-cols-2 gap-1.5">
                            <div className="p-1.5 bg-slate-50 rounded border border-slate-200 flex justify-between items-center text-[11px]">
                              <span className="text-slate-600">Tree Canopy:</span>
                              <span className="font-mono font-bold text-emerald-700">+{workflowStatus.recommendations.target_canopy_increase_pct}%</span>
                            </div>
                            <div className="p-1.5 bg-slate-50 rounded border border-slate-200 flex justify-between items-center text-[11px]">
                              <span className="text-slate-600">Cool Roofs:</span>
                              <span className="font-mono font-bold text-blue-700">{workflowStatus.recommendations.cool_roof_target_pct}%</span>
                            </div>
                          </div>
                          <div className="p-2 bg-emerald-50 rounded border border-emerald-200 flex justify-between items-center">
                            <span className="text-xs font-bold text-emerald-900">Projected City Cooling:</span>
                            <span className="text-xs font-mono font-extrabold text-emerald-700">
                              -{workflowStatus.recommendations.projected_cooling_deg_c}°C
                            </span>
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </>
              )}
            </div>
            )}
          </div>
        </div>
      </aside>
    </>
  );
};

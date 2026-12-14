import React, { useState, useEffect, useRef } from 'react';
import L from 'leaflet';
import { MapPin, Navigation, ShieldAlert } from 'lucide-react';
import { fetchHotspots } from '../services/api';
import { RiskHotspot } from '../types';

export const GisRiskMap: React.FC = () => {
  const [hotspots, setHotspots] = useState<RiskHotspot[]>([]);
  const [selectedHotspot, setSelectedHotspot] = useState<RiskHotspot | null>(null);

  const mapContainerRef = useRef<HTMLDivElement | null>(null);
  const mapInstanceRef = useRef<L.Map | null>(null);
  const layerGroupRef = useRef<L.LayerGroup | null>(null);

  useEffect(() => {
    fetchHotspots().then((data) => {
      setHotspots(data);
      if (data.length > 0) setSelectedHotspot(data[0]);
    });
  }, []);

  // Initialize Leaflet dark-mode map once
  useEffect(() => {
    if (!mapContainerRef.current || mapInstanceRef.current) return;

    const map = L.map(mapContainerRef.current, {
      center: [37.7749, -122.4194],
      zoom: 12,
      zoomControl: true,
    });

    L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
      attribution: '&copy; OpenStreetMap &copy; CARTO',
      subdomains: 'abcd',
      maxZoom: 19,
    }).addTo(map);

    const group = L.layerGroup().addTo(map);
    mapInstanceRef.current = map;
    layerGroupRef.current = group;

    return () => {
      map.remove();
      mapInstanceRef.current = null;
      layerGroupRef.current = null;
    };
  }, []);

  // Sync hotspot markers onto Leaflet map
  useEffect(() => {
    const map = mapInstanceRef.current;
    const group = layerGroupRef.current;
    if (!map || !group) return;

    group.clearLayers();
    if (hotspots.length === 0) return;

    const coords: L.LatLngExpression[] = [];
    hotspots.forEach((spot) => {
      const isCritical = spot.risk_index > 0.8;
      const isSelected = selectedHotspot?.id === spot.id;
      const color = isCritical ? '#EF4444' : '#F59E0B';
      const latLng: L.LatLngExpression = [spot.latitude, spot.longitude];
      coords.push(latLng);

      // Outer risk halo
      L.circleMarker(latLng, {
        radius: isSelected ? 22 : 16,
        color,
        weight: 1,
        opacity: 0.5,
        fillColor: color,
        fillOpacity: 0.18,
      }).addTo(group);

      // Core clickable marker
      const marker = L.circleMarker(latLng, {
        radius: isSelected ? 9 : 7,
        color: isSelected ? '#FFFFFF' : color,
        weight: isSelected ? 2.5 : 1.5,
        fillColor: color,
        fillOpacity: 0.95,
      }).addTo(group);

      marker.bindTooltip(`${spot.name} (${Math.round(spot.risk_index * 100)}%)`, {
        direction: 'top',
        offset: [0, -8],
      });
      marker.on('click', () => {
        setSelectedHotspot(spot);
      });
    });

    if (!selectedHotspot && coords.length > 0) {
      map.fitBounds(L.latLngBounds(coords), { padding: [45, 45], maxZoom: 13 });
    }
  }, [hotspots, selectedHotspot]);

  // Pan smoothly to newly selected hotspot
  useEffect(() => {
    if (selectedHotspot && mapInstanceRef.current) {
      mapInstanceRef.current.panTo([selectedHotspot.latitude, selectedHotspot.longitude], { animate: true });
    }
  }, [selectedHotspot]);

  return (
    <div className="map-grid">
      <div className="glass-panel" style={{ padding: '20px', display: 'flex', flexDirection: 'column', gap: '14px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '8px' }}>
          <div>
            <h2 style={{ fontSize: '1.1rem', fontWeight: 700 }}>Dynamic GIS Traffic Risk Hotspot Map</h2>
            <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
              Interactive street map of spatial near-miss clusters ({hotspots.length} monitored zones)
            </div>
          </div>
          <span className="badge badge-critical">
            Critical Zones ({hotspots.filter((h) => h.risk_index > 0.8).length})
          </span>
        </div>

        <div
          ref={mapContainerRef}
          style={{
            height: '510px',
            borderRadius: '10px',
            border: '1px solid var(--border-strong)',
            overflow: 'hidden',
          }}
        />
      </div>

      {/* Right Column: Hotspot List & Selected Profile */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
        <div className="glass-panel" style={{ padding: '20px', display: 'flex', flexDirection: 'column', gap: '16px' }}>
          <h3 style={{ fontSize: '0.98rem', fontWeight: 700, display: 'flex', alignItems: 'center', gap: '8px' }}>
            <ShieldAlert size={17} color="#F87171" />
            <span>Intersection Risk Profile</span>
          </h3>

          {selectedHotspot ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
              <div>
                <div style={{ fontSize: '1.08rem', fontWeight: 700 }}>{selectedHotspot.name}</div>
                <div className="font-mono" style={{ fontSize: '0.74rem', color: 'var(--text-muted)', marginTop: '2px' }}>
                  {selectedHotspot.latitude.toFixed(4)}, {selectedHotspot.longitude.toFixed(4)}
                </div>
              </div>

              <div style={{ background: 'rgba(255,255,255,0.03)', padding: '14px', borderRadius: '10px', border: '1px solid var(--border-color)' }}>
                <div style={{ fontSize: '0.76rem', color: 'var(--text-secondary)' }}>Aggregate Risk Index</div>
                <div
                  className="font-mono tabular-nums"
                  style={{
                    fontSize: '2rem',
                    fontWeight: 700,
                    color: selectedHotspot.risk_index > 0.8 ? '#EF4444' : '#F59E0B',
                    margin: '4px 0',
                  }}
                >
                  {(selectedHotspot.risk_index * 100).toFixed(0)} / 100
                </div>
                <div style={{ width: '100%', height: '6px', background: 'rgba(255,255,255,0.08)', borderRadius: '4px', overflow: 'hidden' }}>
                  <div
                    style={{
                      width: `${selectedHotspot.risk_index * 100}%`,
                      height: '100%',
                      background: selectedHotspot.risk_index > 0.8 ? '#EF4444' : '#F59E0B',
                    }}
                  />
                </div>
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', fontSize: '0.82rem' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '8px 0', borderBottom: '1px solid var(--border-color)' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Total Near Misses</span>
                  <span className="font-mono tabular-nums" style={{ fontWeight: 700 }}>{selectedHotspot.incident_count}</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '8px 0', borderBottom: '1px solid var(--border-color)' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Last Incident</span>
                  <span className="font-mono" style={{ fontWeight: 600 }}>
                    {new Date(selectedHotspot.last_incident_at).toLocaleTimeString()}
                  </span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '8px 0' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Recommended Action</span>
                  <span style={{ color: selectedHotspot.risk_index > 0.8 ? '#FCA5A5' : '#FCD34D', fontWeight: 600 }}>
                    {selectedHotspot.risk_index > 0.8 ? 'Signal Timing & Speed Calm' : 'Crosswalk Advisory'}
                  </span>
                </div>
              </div>
            </div>
          ) : (
            <div style={{ color: 'var(--text-muted)', fontSize: '0.84rem' }}>Select a marker to inspect intersection telemetry.</div>
          )}
        </div>

        <div className="glass-panel" style={{ padding: '20px', display: 'flex', flexDirection: 'column', gap: '8px' }}>
          <div style={{ fontSize: '0.88rem', fontWeight: 700, display: 'flex', alignItems: 'center', gap: '6px', marginBottom: '4px' }}>
            <Navigation size={15} color="#60A5FA" />
            <span>Monitored Hotspots</span>
          </div>
          {hotspots.map((spot) => {
            const active = selectedHotspot?.id === spot.id;
            const crit = spot.risk_index > 0.8;
            return (
              <button
                key={spot.id}
                onClick={() => setSelectedHotspot(spot)}
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  padding: '9px 11px',
                  borderRadius: '8px',
                  border: active ? '1px solid rgba(59,130,246,0.5)' : '1px solid var(--border-color)',
                  background: active ? 'rgba(59,130,246,0.14)' : 'rgba(255,255,255,0.02)',
                  color: 'var(--text-primary)',
                  fontFamily: 'inherit',
                  fontSize: '0.78rem',
                  cursor: 'pointer',
                  textAlign: 'left',
                }}
              >
                <span style={{ display: 'flex', alignItems: 'center', gap: '7px' }}>
                  <MapPin size={13} color={crit ? '#EF4444' : '#F59E0B'} />
                  <span>{spot.name}</span>
                </span>
                <span className="font-mono tabular-nums" style={{ fontWeight: 700, color: crit ? '#FCA5A5' : '#FCD34D' }}>
                  {Math.round(spot.risk_index * 100)}%
                </span>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
};

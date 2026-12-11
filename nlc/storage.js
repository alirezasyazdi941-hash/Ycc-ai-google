/**
 * IndexedDB Persistence Layer ("ycca-neural-db") with Node.js memory fallback.
 * Preserves 100% compatibility with existing bridge.js & nlc.html?headless=1 checkpoints store.
 */

import { INDEXED_DB_CONFIG } from './constants.js';

const memoryStores = {
  checkpoints: new Map(),
  datasets: new Map(),
  experiences: new Map(),
  reports: new Map(),
};

function hasIndexedDB() {
  return typeof indexedDB !== 'undefined';
}

function openDB() {
  return new Promise((resolve, reject) => {
    if (!hasIndexedDB()) {
      resolve(null);
      return;
    }
    const req = indexedDB.open(INDEXED_DB_CONFIG.name, INDEXED_DB_CONFIG.version);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains('checkpoints')) {
        db.createObjectStore('checkpoints', { keyPath: 'metadata.id' });
      }
      if (!db.objectStoreNames.contains('datasets')) {
        db.createObjectStore('datasets', { keyPath: 'id' });
      }
      if (!db.objectStoreNames.contains('experiences')) {
        db.createObjectStore('experiences', { keyPath: 'id' });
      }
      if (!db.objectStoreNames.contains('reports')) {
        db.createObjectStore('reports', { keyPath: 'id' });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function saveCheckpoint(record) {
  const db = await openDB();
  if (!db) {
    memoryStores.checkpoints.set(record.metadata.id, structuredClone(record));
    return record.metadata.id;
  }
  return new Promise((resolve, reject) => {
    const tx = db.transaction('checkpoints', 'readwrite');
    tx.objectStore('checkpoints').put(record);
    tx.oncomplete = () => resolve(record.metadata.id);
    tx.onerror = () => reject(tx.error);
  });
}

export async function listCheckpoints() {
  const db = await openDB();
  if (!db) {
    return Array.from(memoryStores.checkpoints.values()).sort(
      (a, b) => new Date(b.metadata?.savedAt || 0) - new Date(a.metadata?.savedAt || 0)
    );
  }
  return new Promise((resolve, reject) => {
    const tx = db.transaction('checkpoints', 'readonly');
    const req = tx.objectStore('checkpoints').getAll();
    req.onsuccess = () => {
      const items = (req.result || []).sort(
        (a, b) => new Date(b.metadata?.savedAt || 0) - new Date(a.metadata?.savedAt || 0)
      );
      resolve(items);
    };
    req.onerror = () => reject(req.error);
  });
}

export async function loadLatestCheckpoint() {
  const list = await listCheckpoints();
  return list[0] || null;
}

export async function deleteCheckpoint(id) {
  const db = await openDB();
  if (!db) {
    memoryStores.checkpoints.delete(id);
    return;
  }
  return new Promise((resolve, reject) => {
    const tx = db.transaction('checkpoints', 'readwrite');
    tx.objectStore('checkpoints').delete(id);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function saveDatasetMetadata(entry) {
  const db = await openDB();
  if (!db) {
    memoryStores.datasets.set(entry.id, structuredClone(entry));
    return;
  }
  return new Promise((resolve, reject) => {
    const tx = db.transaction('datasets', 'readwrite');
    tx.objectStore('datasets').put(entry);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function listDatasetMetadata() {
  const db = await openDB();
  if (!db) return Array.from(memoryStores.datasets.values());
  return new Promise((resolve, reject) => {
    const tx = db.transaction('datasets', 'readonly');
    const req = tx.objectStore('datasets').getAll();
    req.onsuccess = () => resolve(req.result || []);
    req.onerror = () => reject(req.error);
  });
}

export async function saveReport(report) {
  const db = await openDB();
  if (!db) {
    memoryStores.reports.set(report.id, structuredClone(report));
    return;
  }
  return new Promise((resolve, reject) => {
    const tx = db.transaction('reports', 'readwrite');
    tx.objectStore('reports').put(report);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function listReports() {
  const db = await openDB();
  if (!db) return Array.from(memoryStores.reports.values());
  return new Promise((resolve, reject) => {
    const tx = db.transaction('reports', 'readonly');
    const req = tx.objectStore('reports').getAll();
    req.onsuccess = () => resolve(req.result || []);
    req.onerror = () => reject(req.error);
  });
}

import { describe, expect, it } from 'vitest';
import { testInterval, type FavourabilityMeta } from './favourability';

const base: FavourabilityMeta['test'] = {
  sites_on_trias: 9,
  sites_in_trias_cells: 8,
  within_trias_auc: 0.74,
  within_trias_auc_ci90: [0.61, 0.86],
};

describe('testInterval', () => {
  it('gives the plain interval without the clustered fields', () => {
    expect(testInterval(base)).toBe('AUC 0.74, 90% interval 0.61–0.86');
  });
  it('adds the clustered interval and the number of groups when present', () => {
    expect(testInterval({ ...base, within_trias_auc_ci90_clustered: [0.64, 0.88], within_trias_clusters: 4 })).toBe(
      'AUC 0.74, 90% interval 0.61–0.86, or 0.64–0.88 counting deposits within 5 km of each other as 4 groups',
    );
  });
});

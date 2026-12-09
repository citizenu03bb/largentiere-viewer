import type { Selection } from './SelectionPanel';

/**
 * Whether a click landed on the ground rather than on a site, fault, vein or borehole: nothing
 * under the cursor, the geology polygons, or (in 3D, with the geology hidden) the terrain mesh.
 */
export const isGroundClick = (layerId: string | undefined, hasObject: boolean): boolean =>
  !layerId || !hasObject || layerId === 'geology' || layerId === 'terrain';

/**
 * What a chip in an answer does to the selection. With a cell selected it is shown beside the
 * cell ('peek'), so the cell's ring, the cell sent with the next question and [C-cell] survive;
 * otherwise it replaces the selection.
 */
export const chipMode = (selection: Selection | null): 'peek' | 'replace' => (selection?.type === 'cell' ? 'peek' : 'replace');
